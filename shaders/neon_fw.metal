// neon_fw.metal — Apple Metal Shading Language (MSL) compute kernels for NeonFW-SLM v2.
//
// Implements:
//   1. neon_fw_backbone_batch — Batched pre-fused FP16 backbone embedding lookup + SiLU
//      for 4-byte lag context (p1, p2, p3, p4) + first-order delta ((p1 - p2) & 255).
//   2. neon_fw_block_predict  — Batched fast-weight neural block forward pass:
//      int8 Q3.4 multi-scale mixing (5 layers) + ReLU-deadzone neural gate +
//      parallel 16-symbol softmax + quantized CDF (TFREQ = 4096, strictly positive).

#include <metal_stdlib>
using namespace metal;

constant uint  N_FW        = 5u;
constant uint  D_HID       = 32u;
constant uint  N_SYM       = 16u;
constant uint  TFREQ       = 4096u;
constant float Q_INV_SCALE = 0.0625f;

inline float neon_fw_silu(float x) {
    float nx = clamp(-x, -10.0f, 10.0f);
    return x / (1.0f + exp(nx));
}

/// Batched pretrained NeonBackbone hidden-layer warmup.
///
/// Layout:
///   fe_tables : 5 concatenated [256][32] FP16 tables (fe1, fe2, fe3, fe4, fed) = 40960 halfs.
///   contexts  : [n_contexts] packed u32 = p1 | (p2 << 8) | (p3 << 16) | (p4 << 24).
///   out_hidden: [n_contexts][32] float32 SiLU hidden activations.
///
/// Dispatch: total threads >= n_contexts * 32 (recommended threadsPerThreadgroup = 32 or 64).
kernel void neon_fw_backbone_batch(
    device const half*  fe_tables  [[buffer(0)]],
    device const uint*  contexts   [[buffer(1)]],
    device float*       out_hidden [[buffer(2)]],
    constant uint&      n_contexts [[buffer(3)]],
    uint                gid        [[thread_position_in_grid]])
{
    uint ctx_idx = gid >> 5;   // gid / 32
    uint j       = gid & 31u;  // gid % 32
    if (ctx_idx >= n_contexts) {
        return;
    }

    uint packed = contexts[ctx_idx];
    uint p1     =  packed        & 255u;
    uint p2     = (packed >> 8)  & 255u;
    uint p3     = (packed >> 16) & 255u;
    uint p4     = (packed >> 24) & 255u;
    uint delta  = (p1 - p2)      & 255u;

    const uint TABLE_STRIDE = 256u * D_HID;
    float acc = float(fe_tables[0u * TABLE_STRIDE + p1    * D_HID + j])
              + float(fe_tables[1u * TABLE_STRIDE + p2    * D_HID + j])
              + float(fe_tables[2u * TABLE_STRIDE + p3    * D_HID + j])
              + float(fe_tables[3u * TABLE_STRIDE + p4    * D_HID + j])
              + float(fe_tables[4u * TABLE_STRIDE + delta * D_HID + j]);

    out_hidden[ctx_idx * D_HID + j] = neon_fw_silu(acc);
}

/// Batched NeonFW-SLM fast-weight neural block prediction + softmax + quantized CDF.
///
/// Layout:
///   fw_rows  : [n_items][5][16] int8 Q3.4 fast-weight logits (O1, O2, O4, O7, S3).
///   gate_w   : [n_items][6]     float32 neural gate weights (5 FW heads + 1 backbone head).
///   bb_logits: [n_items][16]    float32 pretrained backbone logits.
///   bias     : [n_items][16]    float32 per-symbol bias logits.
///   out_probs: [n_items][16]    float32 normalized softmax probabilities.
///   out_cum  : [n_items][17]    uint16 strictly increasing CDF (cum[0]=0, cum[16]=4096).
///
/// Dispatch: threadgroups = (n_items, 1, 1), threadsPerThreadgroup = (16, 1, 1).
kernel void neon_fw_block_predict(
    device const char*   fw_rows   [[buffer(0)]],
    device const float*  gate_w    [[buffer(1)]],
    device const float*  bb_logits [[buffer(2)]],
    device const float*  bias      [[buffer(3)]],
    device float*        out_probs [[buffer(4)]],
    device ushort*       out_cum   [[buffer(5)]],
    constant uint&       n_items   [[buffer(6)]],
    uint                 item_idx  [[threadgroup_position_in_grid]],
    uint                 lane      [[thread_position_in_threadgroup]])
{
    if (item_idx >= n_items || lane >= N_SYM) {
        return;
    }

    threadgroup float  s_val[N_SYM];
    threadgroup ushort s_q[N_SYM];

    // 1. Mix 5 int8 Q3.4 fast-weight layers + backbone logits via ReLU-deadzone neural gate.
    const uint fw_base = item_idx * (N_FW * N_SYM);
    const uint g_base  = item_idx * (N_FW + 1u);
    const uint s_base  = item_idx * N_SYM;

    float logit = bias[s_base + lane];
    for (uint h = 0u; h < N_FW; ++h) {
        float gw = max(gate_w[g_base + h], 0.0f);
        float fw = float(fw_rows[fw_base + h * N_SYM + lane]) * Q_INV_SCALE;
        logit += gw * fw;
    }
    float g_bb = max(gate_w[g_base + N_FW], 0.0f);
    logit += g_bb * bb_logits[s_base + lane];

    // 2. Parallel 16-lane max reduction.
    s_val[lane] = logit;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 8u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            s_val[lane] = max(s_val[lane], s_val[lane + stride]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_logit = s_val[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Exponentiate + parallel 16-lane sum reduction.
    float e = exp(max(logit - max_logit, -10.0f));
    s_val[lane] = e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 8u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            s_val[lane] += s_val[lane + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv_sum = 1.0f / s_val[0];
    float prob    = e * inv_sum;
    out_probs[s_base + lane] = prob;

    // 4. Quantize to strictly positive 12-bit frequencies + Hillis-Steele inclusive prefix sum.
    float scale = inv_sum * float(TFREQ - 32u);
    ushort q = ushort(1u + uint(e * scale));
    s_q[lane] = q;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint offset = 1u; offset < N_SYM; offset <<= 1u) {
        ushort prev = (lane >= offset) ? s_q[lane - offset] : ushort(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        s_q[lane] = ushort(s_q[lane] + prev);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint cum_base = item_idx * (N_SYM + 1u);
    if (lane == 0u) {
        out_cum[cum_base] = ushort(0u);
    }
    out_cum[cum_base + lane + 1u] = (lane == N_SYM - 1u) ? ushort(TFREQ) : s_q[lane];
}

// ============================================================================
// Phase 4: Batched Multi-Block GPU Compression & Decompression Kernels
// ============================================================================
// 4 independent sub-blocks per 32-thread SIMDgroup (8 lanes per block, 2 nibble
// symbols per lane -> 100% SIMD ALU utilization, 4x range-coder parallelism,
// and only 3 shuffles per reduction instead of 4!).
//
// 100% On-Chip `threadgroup` SRAM Hybrid O1 INT8 Fast-Weight + Position-Tracked
// O4 Match Predictor + Forward-Only Division-Free Carryless Range Coder
// (ZERO global DRAM tables, ZERO tg_sym, ZERO backward pass!):
//   - HI0 (O1 int8 fast-weight)      :  64 rows x 16 B = 1,024 B
//   - LO0 (O1+hi int8 fast-weight)   :  32 rows x 16 B =   512 B
//   - PM4 (O4 position match table)  : 512 x u16       = 1,024 B
//   Total: 2,560 bytes (2.5 KiB) per block (10 KiB per 4-block threadgroup -> 3 TGs/core!).

constant uint  RC_TOP         = 1u << 24;
constant uint  RC_BOT         = 1u << 16;

constant uint  HI0_SZ         = 64u;
constant uint  LO0_SZ         = 32u;
constant uint  PM4_SZ         = 512u;

constant uint  HI0_OFF        = 0u;
constant uint  LO0_OFF        = HI0_OFF + HI0_SZ * N_SYM;      // 1,024
constant uint  PM4_OFF        = LO0_OFF + LO0_SZ * N_SYM;      // 1,536
constant uint  FW_BLOCK_BYTES = PM4_OFF + PM4_SZ * 2u;         // 2,560 bytes (2.5 KiB) per block
constant uint  FW_TG_U4       = (FW_BLOCK_BYTES * 4u) >> 4;    // 640 uint4s (20 iters/lane)

constant float GPU_W0_Q       = 0.85f * Q_INV_SCALE;
constant float GPU_LR_FW0_Q   = 0.90f * 16.0f;
constant float GPU_DECAY_FW   = 1.0f - 0.0020f;
constant float GPU_LR_BIAS    = 0.010f;
constant uint  GPU_SKIP_FREQ  = 3900u;

inline float match_boost_hi(uint mlen) {
    return (mlen > 0u) ? min(1.8f + float(mlen) * 1.4f, 7.2f) : 0.0f;
}

inline float match_boost_lo(uint mlen) {
    return (mlen > 0u) ? min(2.4f + float(mlen) * 1.5f, 7.8f) : 0.0f;
}

inline void rc_encode_nibble(
    thread uint&   low,
    thread uint&   range,
    thread uint&   out_pos,
    device uchar*  dst,
    uint           c_lo,
    uint           freq)
{
    range >>= 12;
    low   += c_lo * range;
    range *= freq;
    while ((low ^ (low + range)) < RC_TOP || (range < RC_BOT && ((range = (0u - low) & (RC_BOT - 1u)), true))) {
        dst[out_pos++] = uchar(low >> 24);
        range <<= 8;
        low   <<= 8;
    }
}

inline void rc_decode_update(
    thread uint&        low,
    thread uint&        range,
    thread uint&        code,
    thread uint&        in_pos,
    device const uchar* src,
    uint                c_lo,
    uint                freq)
{
    low   += c_lo * range;
    range *= freq;
    while ((low ^ (low + range)) < RC_TOP || (range < RC_BOT && ((range = (0u - low) & (RC_BOT - 1u)), true))) {
        code  = (code << 8) | uint(src[in_pos++]);
        range <<= 8;
        low   <<= 8;
    }
}

inline uint neon_fw_hash32(uint x) {
    x *= 0x9e3779b1u;
    return x ^ (x >> 16);
}

inline float oct_simd_max(float v) {
    v = max(v, simd_shuffle_xor(v, 4u));
    v = max(v, simd_shuffle_xor(v, 2u));
    v = max(v, simd_shuffle_xor(v, 1u));
    return v;
}

inline float oct_simd_sum(float v) {
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline uint oct_simd_prefix_sum(uint q, uint lane8) {
    uint t = simd_shuffle_up(q, 1u);
    if (lane8 >= 1u) q += t;
    t = simd_shuffle_up(q, 2u);
    if (lane8 >= 2u) q += t;
    t = simd_shuffle_up(q, 4u);
    if (lane8 >= 4u) q += t;
    return q;
}

struct NibblePred2 {
    float2 prob;
    uint   c_lo0;
    uint   c_mid; // == c_hi0 == c_lo1
    uint   c_hi1;
    char2  r0;
};

/// Parallel 8-lane (2 symbols/lane = 16 symbols) nibble prediction in threadgroup SRAM.
inline NibblePred2 neon_fw_predict_nibble2(
    threadgroup const char2* row0,
    float2 bias,
    float2 match_boost,
    uint   lane8)
{
    NibblePred2 p;
    p.r0 = row0[lane8];

    float2 logit = bias + float2(p.r0) * GPU_W0_Q + match_boost;

    // 1. 8-lane max reduction (ONLY 3 shuffles!).
    float max_l = oct_simd_max(max(logit.x, logit.y));

    // 2. Exponentiate + 8-lane sum normalization (2 hardware EX2 + ONLY 3 shuffles!).
    float2 e    = fast::exp2(max(logit - max_l, -10.0f) * 1.44269504f);
    float inv_s = fast::divide(1.0f, oct_simd_sum(e.x + e.y));
    p.prob      = e * inv_s;

    // 3. Strictly positive 12-bit quantized frequencies + 8-lane inclusive prefix sum (ONLY 3 shuffles!).
    uint q0      = 1u + uint(p.prob.x * float(TFREQ - 32u));
    uint q1      = 1u + uint(p.prob.y * float(TFREQ - 32u));
    uint pref    = oct_simd_prefix_sum(q0 + q1, lane8);
    uint c_hi1   = (lane8 == 7u) ? TFREQ : pref;
    uint prev_hi = simd_shuffle_up(c_hi1, 1u);
    uint c_lo0   = (lane8 == 0u) ? 0u : prev_hi;

    p.c_lo0 = c_lo0;
    p.c_mid = c_lo0 + q0;
    p.c_hi1 = c_hi1;
    return p;
}

/// Parallel 8-lane (2 symbols/lane) online SGD update for O1 INT8 fast-weight row and bias.
inline void neon_fw_update_nibble2(
    threadgroup char2* row0,
    thread float2&     bias,
    NibblePred2        p,
    uint               sym,
    uint               lane8)
{
    uint s0 = lane8 << 1;
    float2 target = float2((s0 == sym) ? 1.0f : 0.0f, ((s0 + 1u) == sym) ? 1.0f : 0.0f);
    float2 grad   = target - p.prob;
    bias = clamp(bias + GPU_LR_BIAS * grad, -4.0f, 4.0f);
    float2 n0 = float2(p.r0) * GPU_DECAY_FW + GPU_LR_FW0_Q * grad;
    row0[lane8] = char2(rint(clamp(n0, -127.0f, 127.0f)));
}

/// Batched multi-block GPU compressor: 4 independent blocks per 32-thread SIMDgroup.
///
/// Dispatch: threadgroups = ((n_blocks + 3) / 4, 1, 1), threadsPerThreadgroup = (32, 1, 1).
kernel void neon_fw_compress_blocks_gpu(
    device const uchar* in_data     [[buffer(0)]],
    device const uint*  in_offsets  [[buffer(1)]],
    device const uint*  in_lens     [[buffer(2)]],
    device uchar*       out_data    [[buffer(3)]],
    device const uint*  out_offsets [[buffer(4)]],
    device uint*        out_lens    [[buffer(5)]],
    constant uint&      n_blocks    [[buffer(6)]],
    uint                tg_id       [[threadgroup_position_in_grid]],
    uint                lane        [[thread_position_in_threadgroup]])
{
    uint quad_id   = lane >> 3;       // 0..3 (which of the 4 blocks in this SIMDgroup)
    uint lane8     = lane & 7u;       // 0..7 (2 symbols: 2*lane8 and 2*lane8 + 1)
    uint quad_base = quad_id << 3;    // 0, 8, 16, 24
    uint s0        = lane8 << 1;
    uint s1        = s0 + 1u;
    uint block_id  = (tg_id << 2) + quad_id;
    bool valid     = (block_id < n_blocks);

    uint orig_len     = valid ? in_lens[block_id] : 0u;
    uint max_orig_len = simd_max(orig_len);
    if (max_orig_len == 0u) {
        if (valid && lane8 == 0u) {
            out_lens[block_id] = 0u;
        }
        return;
    }

    threadgroup uint4 tg_fw_u4[FW_TG_U4]; // 16 KiB on-chip SRAM (4 KiB x 4 blocks)

    for (uint i = lane; i < FW_TG_U4; i += 32u) {
        tg_fw_u4[i] = uint4(0u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar* src = valid ? (in_data + in_offsets[block_id]) : in_data;
    device uchar*       dst = valid ? (out_data + out_offsets[block_id]) : out_data;

    threadgroup char*   fw      = reinterpret_cast<threadgroup char*>(tg_fw_u4) + quad_id * FW_BLOCK_BYTES;
    threadgroup char2*  hi0_tbl = reinterpret_cast<threadgroup char2*>(fw + HI0_OFF);
    threadgroup char2*  lo0_tbl = reinterpret_cast<threadgroup char2*>(fw + LO0_OFF);
    threadgroup ushort* pm4_tbl = reinterpret_cast<threadgroup ushort*>(fw + PM4_OFF);

    float2 bias_hi = float2(0.0f);
    float2 bias_lo = float2(0.0f);

    uint p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u;
    uint match_pos = 0u;
    uint match_len = 0u;
    uint rc_low    = 0u;
    uint rc_range  = 0xFFFFFFFFu;
    uint out_pos   = 0u;

    for (uint pos = 0u; pos < max_orig_len; ++pos) {
        bool step_active = (pos < orig_len);
        uint b   = step_active ? uint(src[pos]) : 0u;
        uint hi  = b >> 4;
        uint lo  = b & 15u;

        uint h4 = neon_fw_hash32(p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)) & (PM4_SZ - 1u);
        uint m_info = 0u;
        if (step_active && lane8 == 0u) {
            if (match_len == 0u) {
                uint ref4 = uint(pm4_tbl[h4]);
                if (ref4 > 2u) {
                    uint rpos = ref4 - 1u;
                    if (rpos < pos && uint(src[rpos - 1u]) == p1 && uint(src[rpos - 2u]) == p2) {
                        match_pos = rpos;
                        match_len = 2u;
                    }
                }
            }
            if (match_len > 0u && match_pos < pos) {
                m_info = (match_len << 8) | uint(src[match_pos]);
            } else {
                match_len = 0u;
            }
        }
        m_info = simd_shuffle(m_info, ushort(quad_base));
        uint mlen = m_info >> 8;
        uint mbyt = m_info & 255u;
        uint m_hi = mbyt >> 4;
        uint m_lo = mbyt & 15u;

        // --- High nibble ---
        float hbw = match_boost_hi(mlen);
        float2 h_boost = float2((s0 == m_hi) ? hbw : 0.0f, (s1 == m_hi) ? hbw : 0.0f);
        threadgroup char2* hr0 = hi0_tbl + ((neon_fw_hash32(p1) & (HI0_SZ - 1u)) << 3);
        NibblePred2 hp = neon_fw_predict_nibble2(hr0, bias_hi, h_boost, lane8);
        uint h_sel_lo   = ((hi & 1u) == 0u) ? hp.c_lo0 : hp.c_mid;
        uint h_sel_freq = ((hi & 1u) == 0u) ? (hp.c_mid - hp.c_lo0) : (hp.c_hi1 - hp.c_mid);
        uint h_lo   = simd_shuffle(h_sel_lo,   ushort(quad_base | (hi >> 1)));
        uint h_freq = simd_shuffle(h_sel_freq, ushort(quad_base | (hi >> 1)));
        if (step_active) {
            if (lane8 == 0u) {
                rc_encode_nibble(rc_low, rc_range, out_pos, dst, h_lo, h_freq);
            }
            if (h_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble2(hr0, bias_hi, hp, hi, lane8);
            }
        }

        // --- Low nibble ---
        float lbw = (hi == m_hi) ? match_boost_lo(mlen) : 0.0f;
        float2 l_boost = float2((s0 == m_lo) ? lbw : 0.0f, (s1 == m_lo) ? lbw : 0.0f);
        threadgroup char2* lr0 = lo0_tbl + ((neon_fw_hash32((p1 << 4) | hi) & (LO0_SZ - 1u)) << 3);
        NibblePred2 lp = neon_fw_predict_nibble2(lr0, bias_lo, l_boost, lane8);
        uint l_sel_lo   = ((lo & 1u) == 0u) ? lp.c_lo0 : lp.c_mid;
        uint l_sel_freq = ((lo & 1u) == 0u) ? (lp.c_mid - lp.c_lo0) : (lp.c_hi1 - lp.c_mid);
        uint l_lo   = simd_shuffle(l_sel_lo,   ushort(quad_base | (lo >> 1)));
        uint l_freq = simd_shuffle(l_sel_freq, ushort(quad_base | (lo >> 1)));
        if (step_active) {
            if (lane8 == 0u) {
                rc_encode_nibble(rc_low, rc_range, out_pos, dst, l_lo, l_freq);
                if (pos < 65535u) {
                    pm4_tbl[h4] = ushort(pos + 1u);
                }
                if (mlen > 0u && b == mbyt) {
                    match_pos += 1u;
                    match_len = min(mlen + 1u, 15u);
                } else {
                    match_len = 0u;
                }
            }
            if (l_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble2(lr0, bias_lo, lp, lo, lane8);
            }
        }

        p4 = p3;
        p3 = p2;
        p2 = p1;
        p1 = b;
    }

    if (valid && lane8 == 0u) {
        if (orig_len > 0u) {
            dst[out_pos++] = uchar(rc_low >> 24);
            dst[out_pos++] = uchar(rc_low >> 16);
            dst[out_pos++] = uchar(rc_low >> 8);
            dst[out_pos++] = uchar(rc_low);
        }
        out_lens[block_id] = out_pos;
    }
}

/// Batched multi-block GPU decompressor: 4 independent blocks per 32-thread SIMDgroup.
///
/// Dispatch: threadgroups = ((n_blocks + 3) / 4, 1, 1), threadsPerThreadgroup = (32, 1, 1).
kernel void neon_fw_decompress_blocks_gpu(
    device const uchar* in_data     [[buffer(0)]],
    device const uint*  in_offsets  [[buffer(1)]],
    device const uint*  in_lens     [[buffer(2)]],
    device uchar*       out_data    [[buffer(3)]],
    device const uint*  out_offsets [[buffer(4)]],
    device const uint*  out_lens    [[buffer(5)]],
    constant uint&      n_blocks    [[buffer(6)]],
    uint                tg_id       [[threadgroup_position_in_grid]],
    uint                lane        [[thread_position_in_threadgroup]])
{
    uint quad_id   = lane >> 3;
    uint lane8     = lane & 7u;
    uint quad_base = quad_id << 3;
    uint s0        = lane8 << 1;
    uint s1        = s0 + 1u;
    uint block_id  = (tg_id << 2) + quad_id;
    bool valid     = (block_id < n_blocks);

    uint orig_len     = valid ? out_lens[block_id] : 0u;
    uint max_orig_len = simd_max(orig_len);
    if (max_orig_len == 0u) {
        return;
    }

    threadgroup uint4 tg_fw_u4[FW_TG_U4]; // 16 KiB on-chip SRAM (4 KiB x 4 blocks)

    for (uint i = lane; i < FW_TG_U4; i += 32u) {
        tg_fw_u4[i] = uint4(0u);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    device const uchar* src = valid ? (in_data + in_offsets[block_id]) : in_data;
    device uchar*       dst = valid ? (out_data + out_offsets[block_id]) : out_data;

    threadgroup char*   fw      = reinterpret_cast<threadgroup char*>(tg_fw_u4) + quad_id * FW_BLOCK_BYTES;
    threadgroup char2*  hi0_tbl = reinterpret_cast<threadgroup char2*>(fw + HI0_OFF);
    threadgroup char2*  lo0_tbl = reinterpret_cast<threadgroup char2*>(fw + LO0_OFF);
    threadgroup ushort* pm4_tbl = reinterpret_cast<threadgroup ushort*>(fw + PM4_OFF);

    float2 bias_hi = float2(0.0f);
    float2 bias_lo = float2(0.0f);

    uint p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u;
    uint match_pos = 0u;
    uint match_len = 0u;
    uint rc_low    = 0u;
    uint rc_range  = 0xFFFFFFFFu;
    uint rc_code   = 0u;
    uint in_pos    = 0u;

    if (lane8 == 0u && orig_len > 0u) {
        rc_code = (uint(src[0]) << 24)
                | (uint(src[1]) << 16)
                | (uint(src[2]) << 8)
                |  uint(src[3]);
        in_pos = 4u;
    }

    for (uint pos = 0u; pos < max_orig_len; ++pos) {
        bool step_active = (pos < orig_len);

        uint h4 = neon_fw_hash32(p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)) & (PM4_SZ - 1u);
        uint m_info = 0u;
        if (step_active && lane8 == 0u) {
            if (match_len == 0u) {
                uint ref4 = uint(pm4_tbl[h4]);
                if (ref4 > 2u) {
                    uint rpos = ref4 - 1u;
                    if (rpos < pos && uint(dst[rpos - 1u]) == p1 && uint(dst[rpos - 2u]) == p2) {
                        match_pos = rpos;
                        match_len = 2u;
                    }
                }
            }
            if (match_len > 0u && match_pos < pos) {
                m_info = (match_len << 8) | uint(dst[match_pos]);
            } else {
                match_len = 0u;
            }
        }
        m_info = simd_shuffle(m_info, ushort(quad_base));
        uint mlen = m_info >> 8;
        uint mbyt = m_info & 255u;
        uint m_hi = mbyt >> 4;
        uint m_lo = mbyt & 15u;

        // --- High nibble ---
        float hbw = match_boost_hi(mlen);
        float2 h_boost = float2((s0 == m_hi) ? hbw : 0.0f, (s1 == m_hi) ? hbw : 0.0f);
        threadgroup char2* hr0 = hi0_tbl + ((neon_fw_hash32(p1) & (HI0_SZ - 1u)) << 3);
        NibblePred2 hp = neon_fw_predict_nibble2(hr0, bias_hi, h_boost, lane8);

        if (step_active && lane8 == 0u) {
            rc_range >>= 12;
        }
        uint h_diff   = simd_shuffle(rc_code - rc_low, ushort(quad_base));
        uint h_rsh    = simd_shuffle(rc_range, ushort(quad_base));
        bool h_m_pair = (h_diff >= hp.c_lo0 * h_rsh) && ((lane8 == 7u) || (h_diff < hp.c_hi1 * h_rsh));
        uint h_mask   = (uint(simd_vote::vote_t(simd_ballot(h_m_pair))) >> quad_base) & 0xFFu;
        uint h_pair   = ctz(h_mask);
        bool h_is_odd = (h_diff >= hp.c_mid * h_rsh);
        uint hi       = (h_pair << 1) | (simd_shuffle(uint(h_is_odd), ushort(quad_base | h_pair)));
        uint h_lo_l   = h_is_odd ? hp.c_mid : hp.c_lo0;
        uint h_frq_l  = h_is_odd ? (hp.c_hi1 - hp.c_mid) : (hp.c_mid - hp.c_lo0);
        uint h_lo     = simd_shuffle(h_lo_l,  ushort(quad_base | h_pair));
        uint h_freq   = simd_shuffle(h_frq_l, ushort(quad_base | h_pair));

        if (step_active) {
            if (lane8 == 0u) {
                rc_decode_update(rc_low, rc_range, rc_code, in_pos, src, h_lo, h_freq);
            }
            if (h_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble2(hr0, bias_hi, hp, hi, lane8);
            }
        }

        // --- Low nibble ---
        float lbw = (hi == m_hi) ? match_boost_lo(mlen) : 0.0f;
        float2 l_boost = float2((s0 == m_lo) ? lbw : 0.0f, (s1 == m_lo) ? lbw : 0.0f);
        threadgroup char2* lr0 = lo0_tbl + ((neon_fw_hash32((p1 << 4) | hi) & (LO0_SZ - 1u)) << 3);
        NibblePred2 lp = neon_fw_predict_nibble2(lr0, bias_lo, l_boost, lane8);

        if (step_active && lane8 == 0u) {
            rc_range >>= 12;
        }
        uint l_diff   = simd_shuffle(rc_code - rc_low, ushort(quad_base));
        uint l_rsh    = simd_shuffle(rc_range, ushort(quad_base));
        bool l_m_pair = (l_diff >= lp.c_lo0 * l_rsh) && ((lane8 == 7u) || (l_diff < lp.c_hi1 * l_rsh));
        uint l_mask   = (uint(simd_vote::vote_t(simd_ballot(l_m_pair))) >> quad_base) & 0xFFu;
        uint l_pair   = ctz(l_mask);
        bool l_is_odd = (l_diff >= lp.c_mid * l_rsh);
        uint lo       = (l_pair << 1) | (simd_shuffle(uint(l_is_odd), ushort(quad_base | l_pair)));
        uint l_lo_l   = l_is_odd ? lp.c_mid : lp.c_lo0;
        uint l_frq_l  = l_is_odd ? (lp.c_hi1 - lp.c_mid) : (lp.c_mid - lp.c_lo0);
        uint l_lo     = simd_shuffle(l_lo_l,  ushort(quad_base | l_pair));
        uint l_freq   = simd_shuffle(l_frq_l, ushort(quad_base | l_pair));

        uint b = (hi << 4) | lo;
        if (step_active) {
            if (lane8 == 0u) {
                rc_decode_update(rc_low, rc_range, rc_code, in_pos, src, l_lo, l_freq);
                dst[pos] = uchar(b);
                if (pos < 65535u) {
                    pm4_tbl[h4] = ushort(pos + 1u);
                }
                if (mlen > 0u && b == mbyt) {
                    match_pos += 1u;
                    match_len = min(mlen + 1u, 15u);
                } else {
                    match_len = 0u;
                }
            }
            if (l_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble2(lr0, bias_lo, lp, lo, lane8);
            }
        }

        p4 = p3;
        p3 = p2;
        p2 = p1;
        p1 = b;
    }
}
