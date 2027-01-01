// neon_fw.cu — NVIDIA CUDA C++ compute kernels for NeonFW-SLM v2.
//
// Implements:
//   1. neon_fw_backbone_batch — Batched pre-fused FP16 backbone embedding lookup + SiLU.
//   2. neon_fw_block_predict  — Batched fast-weight neural block forward pass using
//      warp-level __shfl_xor_sync softmax reduction and __shfl_up_sync CDF prefix sum.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

static constexpr uint32_t N_FW        = 5u;
static constexpr uint32_t D_HID       = 32u;
static constexpr uint32_t N_SYM       = 16u;
static constexpr uint32_t TFREQ       = 4096u;
static constexpr float    Q_INV_SCALE = 0.0625f;

__device__ __forceinline__ float neon_fw_silu(float x) {
    float nx = fminf(fmaxf(-x, -10.0f), 10.0f);
    return x / (1.0f + __expf(nx));
}

/// Batched pretrained NeonBackbone hidden-layer warmup.
/// Launch with total threads >= n_contexts * 32 (e.g. blockDim.x = 256).
extern "C" __global__ void neon_fw_backbone_batch(
    const __half*   __restrict__ fe_tables,
    const uint32_t* __restrict__ contexts,
    float*          __restrict__ out_hidden,
    uint32_t                     n_contexts)
{
    const uint32_t gid     = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ctx_idx = gid >> 5;
    const uint32_t j       = gid & 31u;
    if (ctx_idx >= n_contexts) {
        return;
    }

    const uint32_t packed = contexts[ctx_idx];
    const uint32_t p1     =  packed        & 255u;
    const uint32_t p2     = (packed >> 8)  & 255u;
    const uint32_t p3     = (packed >> 16) & 255u;
    const uint32_t p4     = (packed >> 24) & 255u;
    const uint32_t delta  = (p1 - p2)      & 255u;

    constexpr uint32_t TABLE_STRIDE = 256u * D_HID;
    float acc = __half2float(fe_tables[0u * TABLE_STRIDE + p1    * D_HID + j])
              + __half2float(fe_tables[1u * TABLE_STRIDE + p2    * D_HID + j])
              + __half2float(fe_tables[2u * TABLE_STRIDE + p3    * D_HID + j])
              + __half2float(fe_tables[3u * TABLE_STRIDE + p4    * D_HID + j])
              + __half2float(fe_tables[4u * TABLE_STRIDE + delta * D_HID + j]);

    out_hidden[ctx_idx * D_HID + j] = neon_fw_silu(acc);
}

/// Batched NeonFW-SLM fast-weight neural block prediction + warp-level softmax + CDF.
/// Launch with 16 threads per item (e.g. blockDim.x = 256 => 16 items per block).
extern "C" __global__ void neon_fw_block_predict(
    const int8_t*   __restrict__ fw_rows,
    const float*    __restrict__ gate_w,
    const float*    __restrict__ bb_logits,
    const float*    __restrict__ bias,
    float*          __restrict__ out_probs,
    uint16_t*       __restrict__ out_cum,
    uint32_t                     n_items)
{
    const uint32_t gid      = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t item_idx = gid >> 4;   // 16 lanes per item (half-warp)
    const uint32_t lane16   = gid & 15u;
    if (item_idx >= n_items) {
        return;
    }

    // Active mask for the 16-lane half-warp containing this thread.
    const uint32_t half_warp_shift = (threadIdx.x & 16u);
    const uint32_t mask            = 0x0000FFFFu << half_warp_shift;

    const uint32_t fw_base = item_idx * (N_FW * N_SYM);
    const uint32_t g_base  = item_idx * (N_FW + 1u);
    const uint32_t s_base  = item_idx * N_SYM;

    // 1. Mix 5 int8 Q3.4 fast-weight layers + backbone logits via ReLU-deadzone neural gate.
    float logit = bias[s_base + lane16];
    #pragma unroll
    for (uint32_t h = 0u; h < N_FW; ++h) {
        float gw = fmaxf(gate_w[g_base + h], 0.0f);
        float fw = static_cast<float>(fw_rows[fw_base + h * N_SYM + lane16]) * Q_INV_SCALE;
        logit += gw * fw;
    }
    float g_bb = fmaxf(gate_w[g_base + N_FW], 0.0f);
    logit += g_bb * bb_logits[s_base + lane16];

    // 2. Warp-level 16-lane max reduction via __shfl_xor_sync.
    float max_logit = logit;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        max_logit = fmaxf(max_logit, __shfl_xor_sync(mask, max_logit, offset, 16));
    }

    // 3. Exponentiate + warp-level 16-lane sum reduction via __shfl_xor_sync.
    float e   = __expf(fmaxf(logit - max_logit, -10.0f));
    float sum = e;
    #pragma unroll
    for (int offset = 8; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(mask, sum, offset, 16);
    }

    const float inv_sum = 1.0f / sum;
    out_probs[s_base + lane16] = e * inv_sum;

    // 4. Quantize to strictly positive 12-bit frequencies + warp inclusive prefix sum.
    uint32_t q = 1u + static_cast<uint32_t>(e * inv_sum * static_cast<float>(TFREQ - 32u));
    #pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1) {
        uint32_t prev = __shfl_up_sync(mask, q, offset, 16);
        if (lane16 >= static_cast<uint32_t>(offset)) {
            q += prev;
        }
    }

    const uint32_t cum_base = item_idx * (N_SYM + 1u);
    if (lane16 == 0u) {
        out_cum[cum_base] = 0u;
    }
    out_cum[cum_base + lane16 + 1u] = (lane16 == N_SYM - 1u)
        ? static_cast<uint16_t>(TFREQ)
        : static_cast<uint16_t>(q);
}

// ============================================================================
// Phase 4: Batched Multi-Block GPU Compression & Decompression Kernels (CUDA)
// ============================================================================
// 1 Warp (32 threads, lanes 0..15 active for the 16 nibble symbols) per
// independent block (e.g. 64 KiB).

static constexpr uint32_t RANS_L         = 65536u;
static constexpr uint32_t SC_BYTES       = 512u;
static constexpr uint32_t SC_NIBBLES     = SC_BYTES * 2u;

static constexpr uint32_t HI0_SZ         = 256u;
static constexpr uint32_t HI1_SZ         = 1024u;
static constexpr uint32_t HI2_SZ         = 2048u;
static constexpr uint32_t LO0_SZ         = 1024u;
static constexpr uint32_t LO1_SZ         = 1024u;
static constexpr uint32_t LO2_SZ         = 2048u;

static constexpr uint32_t HI0_OFF        = 0u;
static constexpr uint32_t HI1_OFF        = HI0_OFF + HI0_SZ * N_SYM;
static constexpr uint32_t HI2_OFF        = HI1_OFF + HI1_SZ * N_SYM;
static constexpr uint32_t LO0_OFF        = HI2_OFF + HI2_SZ * N_SYM;
static constexpr uint32_t LO1_OFF        = LO0_OFF + LO0_SZ * N_SYM;
static constexpr uint32_t LO2_OFF        = LO1_OFF + LO1_SZ * N_SYM;
static constexpr uint32_t FW_BLOCK_BYTES = LO2_OFF + LO2_SZ * N_SYM; // 118,784 bytes
static constexpr uint32_t FW_BLOCK_U4    = FW_BLOCK_BYTES >> 4;

static constexpr float    GPU_Q_SCALE    = 16.0f;
static constexpr float    GPU_LR_FW0     = 0.70f;
static constexpr float    GPU_LR_FW1     = 1.00f;
static constexpr float    GPU_LR_FW2     = 1.25f;
static constexpr float    GPU_WD_FW      = 0.0020f;
static constexpr float    GPU_LR_GATE    = 0.015f;
static constexpr float    GPU_WD_GATE    = 0.0010f;
static constexpr float    GPU_LR_BIAS    = 0.005f;
static constexpr uint32_t GPU_SKIP_FREQ  = 3880u;
static constexpr uint32_t FULL_WARP_MASK = 0xFFFFFFFFu;

__device__ __forceinline__ uint32_t neon_fw_hash32(uint32_t x) {
    x *= 0x9e3779b1u;
    return x ^ (x >> 16);
}

__device__ __forceinline__ float warp_max_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(FULL_WARP_MASK, v, offset));
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_max_u32(uint32_t v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint32_t other = __shfl_xor_sync(FULL_WARP_MASK, v, offset);
        v = (other > v) ? other : v;
    }
    return v;
}

__device__ __forceinline__ float warp_sum_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(FULL_WARP_MASK, v, offset);
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_prefix_sum16(uint32_t q, uint32_t lane) {
    #pragma unroll
    for (int offset = 1; offset < 16; offset <<= 1) {
        uint32_t prev = __shfl_up_sync(FULL_WARP_MASK, q, offset);
        if (lane >= static_cast<uint32_t>(offset) && lane < N_SYM) {
            q += prev;
        }
    }
    return q;
}

struct NibblePred {
    float    prob;
    uint32_t cum_lo;
    uint32_t cum_hi;
    int8_t   r0;
    int8_t   r1;
    int8_t   r2;
    float    f0;
    float    f1;
    float    f2;
};

__device__ __forceinline__ NibblePred neon_fw_predict_nibble(
    const int8_t* row0,
    const int8_t* row1,
    const int8_t* row2,
    float w0,
    float w1,
    float w2,
    float bias,
    uint32_t lane)
{
    NibblePred p;
    bool active = (lane < N_SYM);

    p.r0 = active ? row0[lane] : int8_t(0);
    p.r1 = active ? row1[lane] : int8_t(0);
    p.r2 = active ? row2[lane] : int8_t(0);

    p.f0 = static_cast<float>(p.r0) * Q_INV_SCALE;
    p.f1 = static_cast<float>(p.r1) * Q_INV_SCALE;
    p.f2 = static_cast<float>(p.r2) * Q_INV_SCALE;

    float logit = active ? (bias + w0 * p.f0 + w1 * p.f1 + w2 * p.f2) : -1e30f;
    float max_l = warp_max_all(logit);

    float e     = active ? __expf(fmaxf(logit - max_l, -10.0f)) : 0.0f;
    float sum_e = warp_sum_all(e);
    float inv_s = 1.0f / sum_e;
    p.prob      = active ? (e * inv_s) : 0.0f;

    uint32_t q    = active ? (1u + static_cast<uint32_t>(e * inv_s * static_cast<float>(TFREQ - 32u))) : 0u;
    uint32_t pref = warp_prefix_sum16(q, lane);
    uint32_t c_hi = (lane == N_SYM - 1u) ? TFREQ : pref;
    uint32_t c_lo = (lane == 0u) ? 0u : __shfl_up_sync(FULL_WARP_MASK, c_hi, 1);

    p.cum_lo = active ? c_lo : 0u;
    p.cum_hi = active ? c_hi : 0u;
    return p;
}

__device__ __forceinline__ void neon_fw_update_nibble(
    int8_t* row0,
    int8_t* row1,
    int8_t* row2,
    float&  w0,
    float&  w1,
    float&  w2,
    float&  bias,
    const NibblePred& p,
    uint32_t sym,
    uint32_t lane)
{
    bool active = (lane < N_SYM);

    float ef0 = warp_sum_all(p.prob * p.f0);
    float ef1 = warp_sum_all(p.prob * p.f1);
    float ef2 = warp_sum_all(p.prob * p.f2);

    float sf0 = __shfl_sync(FULL_WARP_MASK, p.f0, static_cast<int>(sym));
    float sf1 = __shfl_sync(FULL_WARP_MASK, p.f1, static_cast<int>(sym));
    float sf2 = __shfl_sync(FULL_WARP_MASK, p.f2, static_cast<int>(sym));

    w0 = fminf(fmaxf(w0 + GPU_LR_GATE * (sf0 - ef0) - GPU_WD_GATE * w0, 0.0f), 3.0f);
    w1 = fminf(fmaxf(w1 + GPU_LR_GATE * (sf1 - ef1) - GPU_WD_GATE * w1, 0.0f), 3.0f);
    w2 = fminf(fmaxf(w2 + GPU_LR_GATE * (sf2 - ef2) - GPU_WD_GATE * w2, 0.0f), 3.0f);

    if (active) {
        float grad = ((lane == sym) ? 1.0f : 0.0f) - p.prob;
        bias = fminf(fmaxf(bias + GPU_LR_BIAS * grad, -4.0f), 4.0f);

        float n0 = static_cast<float>(p.r0) + (GPU_LR_FW0 * grad - GPU_WD_FW * p.f0) * GPU_Q_SCALE;
        float n1 = static_cast<float>(p.r1) + (GPU_LR_FW1 * grad - GPU_WD_FW * p.f1) * GPU_Q_SCALE;
        float n2 = static_cast<float>(p.r2) + (GPU_LR_FW2 * grad - GPU_WD_FW * p.f2) * GPU_Q_SCALE;

        row0[lane] = static_cast<int8_t>(rintf(fminf(fmaxf(n0, -127.0f), 127.0f)));
        row1[lane] = static_cast<int8_t>(rintf(fminf(fmaxf(n1, -127.0f), 127.0f)));
        row2[lane] = static_cast<int8_t>(rintf(fminf(fmaxf(n2, -127.0f), 127.0f)));
    }
}

/// Batched multi-block GPU compressor: 1 warp (blockDim.x = 32) per independent block.
extern "C" __global__ void neon_fw_compress_blocks_gpu(
    const uint8_t*  __restrict__ in_data,
    const uint32_t* __restrict__ in_offsets,
    const uint32_t* __restrict__ in_lens,
    uint8_t*        __restrict__ out_data,
    const uint32_t* __restrict__ out_offsets,
    uint32_t*       __restrict__ out_lens,
    int8_t*         __restrict__ fw_tables,
    uint32_t                     n_blocks)
{
    const uint32_t block_id = blockIdx.x;
    const uint32_t lane     = threadIdx.x;
    if (block_id >= n_blocks) {
        return;
    }

    uint32_t orig_len = in_lens[block_id];
    if (orig_len == 0u) {
        if (lane == 0u) {
            out_lens[block_id] = 0u;
        }
        return;
    }

    __shared__ uint32_t tg_sym[SC_NIBBLES];

    const uint8_t* src = in_data + in_offsets[block_id];
    uint8_t*       dst = out_data + out_offsets[block_id];
    int8_t*        fw  = fw_tables + static_cast<size_t>(block_id) * static_cast<size_t>(FW_BLOCK_BYTES);

    uint4* fw_u4 = reinterpret_cast<uint4*>(fw);
    for (uint32_t i = lane; i < FW_BLOCK_U4; i += 32u) {
        fw_u4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();

    int8_t* hi0_tbl = fw + HI0_OFF;
    int8_t* hi1_tbl = fw + HI1_OFF;
    int8_t* hi2_tbl = fw + HI2_OFF;
    int8_t* lo0_tbl = fw + LO0_OFF;
    int8_t* lo1_tbl = fw + LO1_OFF;
    int8_t* lo2_tbl = fw + LO2_OFF;

    float w_hi0 = 0.40f, w_hi1 = 0.20f, w_hi2 = 0.20f;
    float w_lo0 = 0.40f, w_lo1 = 0.20f, w_lo2 = 0.20f;
    float bias_hi = 0.0f;
    float bias_lo = 0.0f;

    uint32_t p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u;
    uint32_t out_pos = 0u;

    for (uint32_t chunk_start = 0u; chunk_start < orig_len; chunk_start += SC_BYTES) {
        uint32_t chunk_len = (orig_len - chunk_start < SC_BYTES) ? (orig_len - chunk_start) : SC_BYTES;
        uint32_t n_nibbles = chunk_len * 2u;

        for (uint32_t step = 0u; step < chunk_len; ++step) {
            uint32_t b  = static_cast<uint32_t>(src[chunk_start + step]);
            uint32_t hi = b >> 4;
            uint32_t lo = b & 15u;

            uint32_t hc0 = p1;
            uint32_t hc1 = neon_fw_hash32(p1 | (p2 << 8)) & (HI1_SZ - 1u);
            uint32_t hc2 = neon_fw_hash32(p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)) & (HI2_SZ - 1u);

            int8_t* hr0 = hi0_tbl + (hc0 << 4);
            int8_t* hr1 = hi1_tbl + (hc1 << 4);
            int8_t* hr2 = hi2_tbl + (hc2 << 4);

            NibblePred hp = neon_fw_predict_nibble(hr0, hr1, hr2, w_hi0, w_hi1, w_hi2, bias_hi, lane);
            uint32_t h_lo   = __shfl_sync(FULL_WARP_MASK, hp.cum_lo, static_cast<int>(hi));
            uint32_t h_freq = __shfl_sync(FULL_WARP_MASK, hp.cum_hi - hp.cum_lo, static_cast<int>(hi));
            if (lane == 0u) {
                tg_sym[step * 2u] = h_lo | (h_freq << 16);
            }
            if (h_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble(hr0, hr1, hr2, w_hi0, w_hi1, w_hi2, bias_hi, hp, hi, lane);
            }

            uint32_t lc0 = neon_fw_hash32((p1 << 4) | hi) & (LO0_SZ - 1u);
            uint32_t lc1 = neon_fw_hash32((p1 << 12) | (p2 << 4) | hi) & (LO1_SZ - 1u);
            uint32_t lc2 = neon_fw_hash32(((p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)) ^ (hi * 0x9e3779b1u))) & (LO2_SZ - 1u);

            int8_t* lr0 = lo0_tbl + (lc0 << 4);
            int8_t* lr1 = lo1_tbl + (lc1 << 4);
            int8_t* lr2 = lo2_tbl + (lc2 << 4);

            NibblePred lp = neon_fw_predict_nibble(lr0, lr1, lr2, w_lo0, w_lo1, w_lo2, bias_lo, lane);
            uint32_t l_lo   = __shfl_sync(FULL_WARP_MASK, lp.cum_lo, static_cast<int>(lo));
            uint32_t l_freq = __shfl_sync(FULL_WARP_MASK, lp.cum_hi - lp.cum_lo, static_cast<int>(lo));
            if (lane == 0u) {
                tg_sym[step * 2u + 1u] = l_lo | (l_freq << 16);
            }
            if (l_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble(lr0, lr1, lr2, w_lo0, w_lo1, w_lo2, bias_lo, lp, lo, lane);
            }

            p4 = p3;
            p3 = p2;
            p2 = p1;
            p1 = b;
        }

        if (lane == 0u) {
            uint32_t state      = RANS_L;
            uint32_t words_base = out_pos + 4u;
            uint32_t n_words    = 0u;
            for (int k = static_cast<int>(n_nibbles) - 1; k >= 0; --k) {
                uint32_t packed = tg_sym[k];
                uint32_t c_lo   = packed & 0xFFFFu;
                uint32_t freq   = packed >> 16;
                if (state >= (freq << 20)) {
                    uint32_t wpos = words_base + n_words * 2u;
                    dst[wpos]      = static_cast<uint8_t>(state & 0xFFu);
                    dst[wpos + 1u] = static_cast<uint8_t>((state >> 8) & 0xFFu);
                    n_words++;
                    state >>= 16;
                }
                uint32_t q = static_cast<uint32_t>(static_cast<float>(state) * (1.0f / static_cast<float>(freq)));
                if (q > 0xFFFFFu) {
                    q = 0xFFFFFu;
                }
                uint32_t prod = q * freq;
                while (prod > state) {
                    q -= 1u;
                    prod -= freq;
                }
                while (state - prod >= freq) {
                    q += 1u;
                    prod += freq;
                }
                state = (q << 12) + (state - prod) + c_lo;
            }

            dst[out_pos]      = static_cast<uint8_t>(state & 0xFFu);
            dst[out_pos + 1u] = static_cast<uint8_t>((state >> 8) & 0xFFu);
            dst[out_pos + 2u] = static_cast<uint8_t>((state >> 16) & 0xFFu);
            dst[out_pos + 3u] = static_cast<uint8_t>((state >> 24) & 0xFFu);

            for (uint32_t lo_i = 0u, hi_i = n_words; lo_i + 1u < hi_i; ) {
                --hi_i;
                uint32_t a = words_base + lo_i * 2u;
                uint32_t b = words_base + hi_i * 2u;
                uint8_t t0 = dst[a];
                uint8_t t1 = dst[a + 1u];
                dst[a]      = dst[b];
                dst[a + 1u] = dst[b + 1u];
                dst[b]      = t0;
                dst[b + 1u] = t1;
                ++lo_i;
            }
            out_pos = words_base + n_words * 2u;
        }
    }

    if (lane == 0u) {
        out_lens[block_id] = out_pos;
    }
}

/// Batched multi-block GPU decompressor: 1 warp (blockDim.x = 32) per independent block.
extern "C" __global__ void neon_fw_decompress_blocks_gpu(
    const uint8_t*  __restrict__ in_data,
    const uint32_t* __restrict__ in_offsets,
    const uint32_t* __restrict__ in_lens,
    uint8_t*        __restrict__ out_data,
    const uint32_t* __restrict__ out_offsets,
    const uint32_t* __restrict__ out_lens,
    int8_t*         __restrict__ fw_tables,
    uint32_t                     n_blocks)
{
    const uint32_t block_id = blockIdx.x;
    const uint32_t lane     = threadIdx.x;
    if (block_id >= n_blocks) {
        return;
    }

    uint32_t orig_len = out_lens[block_id];
    if (orig_len == 0u) {
        return;
    }

    const uint8_t* src = in_data + in_offsets[block_id];
    uint8_t*       dst = out_data + out_offsets[block_id];
    int8_t*        fw  = fw_tables + static_cast<size_t>(block_id) * static_cast<size_t>(FW_BLOCK_BYTES);

    uint4* fw_u4 = reinterpret_cast<uint4*>(fw);
    for (uint32_t i = lane; i < FW_BLOCK_U4; i += 32u) {
        fw_u4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();

    int8_t* hi0_tbl = fw + HI0_OFF;
    int8_t* hi1_tbl = fw + HI1_OFF;
    int8_t* hi2_tbl = fw + HI2_OFF;
    int8_t* lo0_tbl = fw + LO0_OFF;
    int8_t* lo1_tbl = fw + LO1_OFF;
    int8_t* lo2_tbl = fw + LO2_OFF;

    float w_hi0 = 0.40f, w_hi1 = 0.20f, w_hi2 = 0.20f;
    float w_lo0 = 0.40f, w_lo1 = 0.20f, w_lo2 = 0.20f;
    float bias_hi = 0.0f;
    float bias_lo = 0.0f;

    uint32_t p1 = 0u, p2 = 0u, p3 = 0u, p4 = 0u;
    uint32_t in_pos = 0u;

    for (uint32_t chunk_start = 0u; chunk_start < orig_len; chunk_start += SC_BYTES) {
        uint32_t chunk_len = (orig_len - chunk_start < SC_BYTES) ? (orig_len - chunk_start) : SC_BYTES;

        uint32_t state = 0u;
        if (lane == 0u) {
            state = static_cast<uint32_t>(src[in_pos])
                  | (static_cast<uint32_t>(src[in_pos + 1u]) << 8)
                  | (static_cast<uint32_t>(src[in_pos + 2u]) << 16)
                  | (static_cast<uint32_t>(src[in_pos + 3u]) << 24);
            in_pos += 4u;
        }

        for (uint32_t step = 0u; step < chunk_len; ++step) {
            uint32_t hc0 = p1;
            uint32_t hc1 = neon_fw_hash32(p1 | (p2 << 8)) & (HI1_SZ - 1u);
            uint32_t hc2 = neon_fw_hash32(p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)) & (HI2_SZ - 1u);

            int8_t* hr0 = hi0_tbl + (hc0 << 4);
            int8_t* hr1 = hi1_tbl + (hc1 << 4);
            int8_t* hr2 = hi2_tbl + (hc2 << 4);

            NibblePred hp = neon_fw_predict_nibble(hr0, hr1, hr2, w_hi0, w_hi1, w_hi2, bias_hi, lane);

            uint32_t h_slot  = __shfl_sync(FULL_WARP_MASK, state & (TFREQ - 1u), 0);
            bool     h_match = (lane < N_SYM) && (h_slot >= hp.cum_lo) && (h_slot < hp.cum_hi);
            uint32_t hi      = warp_max_u32(h_match ? lane : 0u);
            uint32_t h_lo    = __shfl_sync(FULL_WARP_MASK, hp.cum_lo, static_cast<int>(hi));
            uint32_t h_freq  = __shfl_sync(FULL_WARP_MASK, hp.cum_hi - hp.cum_lo, static_cast<int>(hi));

            if (lane == 0u) {
                state = h_freq * (state >> 12) + (h_slot - h_lo);
                if (state < RANS_L) {
                    uint32_t w = static_cast<uint32_t>(src[in_pos])
                               | (static_cast<uint32_t>(src[in_pos + 1u]) << 8);
                    in_pos += 2u;
                    state = (state << 16) | w;
                }
            }
            if (h_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble(hr0, hr1, hr2, w_hi0, w_hi1, w_hi2, bias_hi, hp, hi, lane);
            }

            uint32_t lc0 = neon_fw_hash32((p1 << 4) | hi) & (LO0_SZ - 1u);
            uint32_t lc1 = neon_fw_hash32((p1 << 12) | (p2 << 4) | hi) & (LO1_SZ - 1u);
            uint32_t lc2 = neon_fw_hash32(((p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)) ^ (hi * 0x9e3779b1u))) & (LO2_SZ - 1u);

            int8_t* lr0 = lo0_tbl + (lc0 << 4);
            int8_t* lr1 = lo1_tbl + (lc1 << 4);
            int8_t* lr2 = lo2_tbl + (lc2 << 4);

            NibblePred lp = neon_fw_predict_nibble(lr0, lr1, lr2, w_lo0, w_lo1, w_lo2, bias_lo, lane);

            uint32_t l_slot  = __shfl_sync(FULL_WARP_MASK, state & (TFREQ - 1u), 0);
            bool     l_match = (lane < N_SYM) && (l_slot >= lp.cum_lo) && (l_slot < lp.cum_hi);
            uint32_t lo      = warp_max_u32(l_match ? lane : 0u);
            uint32_t l_lo    = __shfl_sync(FULL_WARP_MASK, lp.cum_lo, static_cast<int>(lo));
            uint32_t l_freq  = __shfl_sync(FULL_WARP_MASK, lp.cum_hi - lp.cum_lo, static_cast<int>(lo));

            if (lane == 0u) {
                state = l_freq * (state >> 12) + (l_slot - l_lo);
                if (state < RANS_L) {
                    uint32_t w = static_cast<uint32_t>(src[in_pos])
                               | (static_cast<uint32_t>(src[in_pos + 1u]) << 8);
                    in_pos += 2u;
                    state = (state << 16) | w;
                }
            }
            if (l_freq < GPU_SKIP_FREQ) {
                neon_fw_update_nibble(lr0, lr1, lr2, w_lo0, w_lo1, w_lo2, bias_lo, lp, lo, lane);
            }

            uint32_t b = (hi << 4) | lo;
            if (lane == 0u) {
                dst[chunk_start + step] = static_cast<uint8_t>(b);
            }

            p4 = p3;
            p3 = p2;
            p2 = p1;
            p1 = b;
        }
    }
}
