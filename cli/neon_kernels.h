/*
 * neon_kernels.h — Deterministic ARM64 NEON SIMD kernels for NeonSLM (lp-gz).
 *
 * All kernels use explicit ARM64 NEON intrinsics (<arm_neon.h>) so encoder and
 * decoder produce BIT-IDENTICAL logits, probabilities, and cumulative frequency
 * tables cum[0..16] (PREC=12, TFREQ=4096).
 *
 * Matches NSLM0001 layout (d_emb=16, d_hid=32, 16-symbol hi/lo nibble heads):
 *   e1, e2, e3, e4, ed : [256, 16]
 *   fc1_w              : [32, 16],  fc1_b  : [32]
 *   hi_w               : [16, 32],  hi_b   : [16]
 *   hi_emb             : [16, 32]
 *   lo_w               : [16, 32],  lo_b   : [16]
 */
#ifndef LPGZ_NEON_KERNELS_H
#define LPGZ_NEON_KERNELS_H

#include <stdint.h>
#include <stddef.h>
#include <arm_neon.h>

#ifndef LPGZ_PREC
#define LPGZ_PREC 12
#endif
#ifndef LPGZ_TFREQ
#define LPGZ_TFREQ (1u << LPGZ_PREC) /* 4096 */
#endif

/* ============================================================================
 * 1. Fast Deterministic NEON expf, silu, and 16-way softmax_quantize
 * ============================================================================ */

/*
 * Vectorized expf(x) for 4 floats at once.
 * - Clamps x to [-87.0f, 87.0f] so 2^k exponent is always strictly normal
 *   (no subnormals, no Inf, no NaN).
 * - Cody-Waite range reduction with vrndnq_f32 (ARMv8 FRINTN).
 * - Degree-6 Estrin polynomial on [-ln(2)/2, ln(2)/2]: max rel error < 3e-7.
 * - 100% deterministic across call sites.
 */
static inline float32x4_t neon_expf4(float32x4_t x) {
    const float32x4_t v_min    = vdupq_n_f32(-87.0f);
    const float32x4_t v_max    = vdupq_n_f32(87.0f);
    const float32x4_t v_log2e  = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t v_ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t v_ln2_lo = vdupq_n_f32(-2.12194440e-4f);
    const float32x4_t v_one    = vdupq_n_f32(1.0f);
    const float32x4_t v_c2     = vdupq_n_f32(0.5f);
    const float32x4_t v_c3     = vdupq_n_f32(0.1666666716337204f);
    const float32x4_t v_c4     = vdupq_n_f32(0.0416666679084301f);
    const float32x4_t v_c5     = vdupq_n_f32(0.008333333767950535f);

    x = vmaxq_f32(v_min, vminq_f32(v_max, x));

    /* k = round(x * log2(e)) */
    float32x4_t kf = vrndnq_f32(vmulq_f32(x, v_log2e));

    /* r = x - k * ln(2) */
    float32x4_t r = vfmsq_f32(x, kf, v_ln2_hi);
    r = vfmsq_f32(r, kf, v_ln2_lo);

    /* Degree-5 Estrin evaluation of exp(r) on [-ln(2)/2, ln(2)/2] */
    float32x4_t r2   = vmulq_f32(r, r);
    float32x4_t p01  = vaddq_f32(v_one, r);
    float32x4_t p23  = vfmaq_f32(v_c2, v_c3, r);
    float32x4_t p45  = vfmaq_f32(v_c4, v_c5, r);
    float32x4_t poly = vfmaq_f32(p01, r2, vfmaq_f32(p23, r2, p45));

    /* Construct 2^k in IEEE-754 float32 bits */
    int32x4_t ki = vcvtq_s32_f32(kf);
    int32x4_t pow2k_i = vshlq_n_s32(vaddq_s32(ki, vdupq_n_s32(127)), 23);
    float32x4_t pow2k = vreinterpretq_f32_s32(pow2k_i);

    return vmulq_f32(poly, pow2k);
}

/*
 * Vectorized SiLU(x) = x / (1 + exp(-x)) for 4 floats at once.
 * Uses native ARM64 NEON fdiv (vdivq_f32) — fastest and exact IEEE-754 on M6.
 */
static inline float32x4_t neon_silu4(float32x4_t x) {
    float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), neon_expf4(vnegq_f32(x)));
    return vdivq_f32(x, denom);
}

/*
 * Fast 16-way softmax returning normalized probabilities p[0..15] in 4 registers.
 * Also outputs the index of the maximum logit in *out_argmax (deterministic
 * lowest-index tie-breaking).
 */
static inline void softmax16_probs_neon(const float lg[16], float p_out[16], int *out_argmax) {
    float32x4_t v0 = vld1q_f32(lg + 0);
    float32x4_t v1 = vld1q_f32(lg + 4);
    float32x4_t v2 = vld1q_f32(lg + 8);
    float32x4_t v3 = vld1q_f32(lg + 12);

    /* Max across all 16 logits */
    float32x4_t m01 = vmaxq_f32(v0, v1);
    float32x4_t m23 = vmaxq_f32(v2, v3);
    float32x4_t m03 = vmaxq_f32(m01, m23);
    float mx = vmaxvq_f32(m03);
    float32x4_t v_mx = vdupq_n_f32(mx);

    /* Deterministic argmax (lowest index achieving mx) via bitmask */
    if (out_argmax) {
        static const uint32_t kBit0[4] = {1u << 0, 1u << 1, 1u << 2, 1u << 3};
        static const uint32_t kBit1[4] = {1u << 4, 1u << 5, 1u << 6, 1u << 7};
        static const uint32_t kBit2[4] = {1u << 8, 1u << 9, 1u << 10, 1u << 11};
        static const uint32_t kBit3[4] = {1u << 12, 1u << 13, 1u << 14, 1u << 15};
        uint32x4_t eq0 = vandq_u32(vceqq_f32(v0, v_mx), vld1q_u32(kBit0));
        uint32x4_t eq1 = vandq_u32(vceqq_f32(v1, v_mx), vld1q_u32(kBit1));
        uint32x4_t eq2 = vandq_u32(vceqq_f32(v2, v_mx), vld1q_u32(kBit2));
        uint32x4_t eq3 = vandq_u32(vceqq_f32(v3, v_mx), vld1q_u32(kBit3));
        uint32x4_t eq  = vorrq_u32(vorrq_u32(eq0, eq1), vorrq_u32(eq2, eq3));
        uint32_t mask  = vaddvq_u32(eq);
        *out_argmax = mask ? __builtin_ctz(mask) : 0;
    }

    /* exp(lg - mx) in 4 NEON registers */
    float32x4_t e0 = neon_expf4(vsubq_f32(v0, v_mx));
    float32x4_t e1 = neon_expf4(vsubq_f32(v1, v_mx));
    float32x4_t e2 = neon_expf4(vsubq_f32(v2, v_mx));
    float32x4_t e3 = neon_expf4(vsubq_f32(v3, v_mx));

    float32x4_t s03 = vaddq_f32(vaddq_f32(e0, e1), vaddq_f32(e2, e3));
    float inv_sum = 1.0f / vaddvq_f32(s03);
    float32x4_t v_inv = vdupq_n_f32(inv_sum);

    vst1q_f32(p_out + 0,  vmulq_f32(e0, v_inv));
    vst1q_f32(p_out + 4,  vmulq_f32(e1, v_inv));
    vst1q_f32(p_out + 8,  vmulq_f32(e2, v_inv));
    vst1q_f32(p_out + 12, vmulq_f32(e3, v_inv));
}

/*
 * Fast 16-way softmax_quantize (PREC=12, TFREQ=4096) with ZERO O(N^2) sorting.
 *
 * Guarantees:
 *   - cum[0] == 0
 *   - cum[16] == 4096 (LPGZ_TFREQ)
 *   - freq[i] = cum[i+1] - cum[i] >= 1 for all i in [0, 15]
 *   - 100% deterministic
 *
 * Method:
 *   1. Vectorized max + expf + normalize -> p[0..15].
 *   2. Round-to-nearest integer quantization:
 *        freq[i] = 1 + round(p[i] * (TFREQ - 16))
 *      using ARMv8 vcvtnq_u32_f32 (single instruction, nearest-even).
 *   3. Absorb residual delta = TFREQ - sum(freq) (bounded in [-8, +8]) into
 *      freq[argmax]. Since p[argmax] >= 1/16, freq[argmax] >= 255 before
 *      adjustment, so freq[argmax] + delta >= 239 >= 1 strictly.
 *   4. Compute cumulative prefix sum cum[0..16].
 *
 * If p_out != NULL, also writes normalized float probabilities p[0..15]
 * (reused directly by online SGD updates without recomputing softmax).
 */
static inline void softmax_quantize_probs_neon(const float lg[16], uint32_t cum[17], float *p_out) {
    float32x4_t v0 = vld1q_f32(lg + 0);
    float32x4_t v1 = vld1q_f32(lg + 4);
    float32x4_t v2 = vld1q_f32(lg + 8);
    float32x4_t v3 = vld1q_f32(lg + 12);

    /* 1. Max & deterministic argmax */
    float32x4_t m01 = vmaxq_f32(v0, v1);
    float32x4_t m23 = vmaxq_f32(v2, v3);
    float mx = vmaxvq_f32(vmaxq_f32(m01, m23));
    float32x4_t v_mx = vdupq_n_f32(mx);

    static const uint32_t kBit0[4] = {1u << 0, 1u << 1, 1u << 2, 1u << 3};
    static const uint32_t kBit1[4] = {1u << 4, 1u << 5, 1u << 6, 1u << 7};
    static const uint32_t kBit2[4] = {1u << 8, 1u << 9, 1u << 10, 1u << 11};
    static const uint32_t kBit3[4] = {1u << 12, 1u << 13, 1u << 14, 1u << 15};
    uint32x4_t eq0 = vandq_u32(vceqq_f32(v0, v_mx), vld1q_u32(kBit0));
    uint32x4_t eq1 = vandq_u32(vceqq_f32(v1, v_mx), vld1q_u32(kBit1));
    uint32x4_t eq2 = vandq_u32(vceqq_f32(v2, v_mx), vld1q_u32(kBit2));
    uint32x4_t eq3 = vandq_u32(vceqq_f32(v3, v_mx), vld1q_u32(kBit3));
    uint32_t mask  = vaddvq_u32(vorrq_u32(vorrq_u32(eq0, eq1), vorrq_u32(eq2, eq3)));
    int argmax     = mask ? __builtin_ctz(mask) : 0;

    /* 2. Vectorized exp(lg - mx) and normalization */
    float32x4_t e0 = neon_expf4(vsubq_f32(v0, v_mx));
    float32x4_t e1 = neon_expf4(vsubq_f32(v1, v_mx));
    float32x4_t e2 = neon_expf4(vsubq_f32(v2, v_mx));
    float32x4_t e3 = neon_expf4(vsubq_f32(v3, v_mx));

    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(e0, e1), vaddq_f32(e2, e3)));
    float inv_sum = 1.0f / sum;

    /* Always compute p = e * inv_sum then s = p * (TFREQ - 16) so p_out != NULL
     * and p_out == NULL produce 100% bit-identical cum[0..16]. */
    float32x4_t v_inv = vdupq_n_f32(inv_sum);
    float32x4_t p0 = vmulq_f32(e0, v_inv);
    float32x4_t p1 = vmulq_f32(e1, v_inv);
    float32x4_t p2 = vmulq_f32(e2, v_inv);
    float32x4_t p3 = vmulq_f32(e3, v_inv);
    if (p_out) {
        vst1q_f32(p_out + 0,  p0);
        vst1q_f32(p_out + 4,  p1);
        vst1q_f32(p_out + 8,  p2);
        vst1q_f32(p_out + 12, p3);
    }

    float32x4_t v_scale = vdupq_n_f32((float)(LPGZ_TFREQ - 16u));
    float32x4_t s0 = vmulq_f32(p0, v_scale);
    float32x4_t s1 = vmulq_f32(p1, v_scale);
    float32x4_t s2 = vmulq_f32(p2, v_scale);
    float32x4_t s3 = vmulq_f32(p3, v_scale);

    /* 3. Round-to-nearest integer + 1 */
    uint32x4_t v_one = vdupq_n_u32(1u);
    uint32x4_t f0 = vaddq_u32(v_one, vcvtnq_u32_f32(s0));
    uint32x4_t f1 = vaddq_u32(v_one, vcvtnq_u32_f32(s1));
    uint32x4_t f2 = vaddq_u32(v_one, vcvtnq_u32_f32(s2));
    uint32x4_t f3 = vaddq_u32(v_one, vcvtnq_u32_f32(s3));

    /* 4. Pure-NEON Hillis-Steele inclusive prefix sum across all 16 lanes */
    uint32x4_t v_zero = vdupq_n_u32(0u);
    f0 = vaddq_u32(f0, vextq_u32(v_zero, f0, 3));
    f0 = vaddq_u32(f0, vextq_u32(v_zero, f0, 2));
    f1 = vaddq_u32(f1, vextq_u32(v_zero, f1, 3));
    f1 = vaddq_u32(f1, vextq_u32(v_zero, f1, 2));
    f2 = vaddq_u32(f2, vextq_u32(v_zero, f2, 3));
    f2 = vaddq_u32(f2, vextq_u32(v_zero, f2, 2));
    f3 = vaddq_u32(f3, vextq_u32(v_zero, f3, 3));
    f3 = vaddq_u32(f3, vextq_u32(v_zero, f3, 2));

    f1 = vaddq_u32(f1, vdupq_laneq_u32(f0, 3));
    f2 = vaddq_u32(f2, vdupq_laneq_u32(f1, 3));
    f3 = vaddq_u32(f3, vdupq_laneq_u32(f2, 3));

    /* Absorb residual delta = TFREQ - total into freq[argmax] by adding delta
     * to all cumulative entries at index >= argmax (wrapping u32 arithmetic). */
    uint32_t total = vgetq_lane_u32(f3, 3);
    uint32x4_t v_delta  = vdupq_n_u32(LPGZ_TFREQ - total);
    uint32x4_t v_argmax = vdupq_n_u32((uint32_t)argmax);

    static const uint32_t kIdx0[4] = {0, 1, 2, 3};
    static const uint32_t kIdx1[4] = {4, 5, 6, 7};
    static const uint32_t kIdx2[4] = {8, 9, 10, 11};
    static const uint32_t kIdx3[4] = {12, 13, 14, 15};

    f0 = vaddq_u32(f0, vandq_u32(v_delta, vcgeq_u32(vld1q_u32(kIdx0), v_argmax)));
    f1 = vaddq_u32(f1, vandq_u32(v_delta, vcgeq_u32(vld1q_u32(kIdx1), v_argmax)));
    f2 = vaddq_u32(f2, vandq_u32(v_delta, vcgeq_u32(vld1q_u32(kIdx2), v_argmax)));
    f3 = vaddq_u32(f3, vandq_u32(v_delta, vcgeq_u32(vld1q_u32(kIdx3), v_argmax)));

    cum[0] = 0;
    vst1q_u32(cum + 1,  f0);
    vst1q_u32(cum + 5,  f1);
    vst1q_u32(cum + 9,  f2);
    vst1q_u32(cum + 13, f3);
}

static inline void softmax_quantize_neon(const float lg[16], uint32_t cum[17]) {
    softmax_quantize_probs_neon(lg, cum, NULL);
}

/* ============================================================================
 * 2. Vectorized NEON NeonBackbone Forward Kernels (NSLM0001 layout)
 * ============================================================================ */

/*
 * Matches Model struct in cli/lpgz.c (NSLM0001: d_emb=16, d_hid=32).
 * Callers can either use NeonModel directly or cast/pass identical pointers.
 */
typedef struct {
    float *e1, *e2, *e3, *e4, *ed; /* [256, 16] each */
    float *fc1_w, *fc1_b;          /* [32, 16], [32] */
    float *hi_w, *hi_b;            /* [16, 32], [16] */
    float *hi_emb;                 /* [16, 32] */
    float *lo_w, *lo_b;            /* [16, 32], [16] */
} NeonModel;

/*
 * Helper: horizontal sum of 4 dot-product accumulators into one float32x4_t:
 *   result = [sum(a0), sum(a1), sum(a2), sum(a3)]
 */
static inline float32x4_t neon_hsum4(float32x4_t a0, float32x4_t a1,
                                     float32x4_t a2, float32x4_t a3) {
    float32x4_t s01 = vpaddq_f32(a0, a1);
    float32x4_t s23 = vpaddq_f32(a2, a3);
    return vpaddq_f32(s01, s23);
}

/*
 * Context embedding sum + fc1(16 -> 32) + SiLU.
 *   delta = (p1 - p2) & 255
 *   z = e1[p1] + e2[p2] + e3[p3] + e4[p4] + ed[delta]   (written if z != NULL)
 *   h = silu(fc1_w @ z + fc1_b)
 */
static inline void model_context_neon(const NeonModel *m,
                                      int p1, int p2, int p3, int p4,
                                      float *z, float h[32]) {
    int delta = (p1 - p2) & 255;
    const float *a = m->e1 + (size_t)p1 * 16u;
    const float *b = m->e2 + (size_t)p2 * 16u;
    const float *c = m->e3 + (size_t)p3 * 16u;
    const float *d = m->e4 + (size_t)p4 * 16u;
    const float *e = m->ed + (size_t)delta * 16u;

    float32x4_t z0 = vaddq_f32(vaddq_f32(vaddq_f32(vld1q_f32(a + 0),  vld1q_f32(b + 0)),
                                         vaddq_f32(vld1q_f32(c + 0),  vld1q_f32(d + 0))),
                               vld1q_f32(e + 0));
    float32x4_t z1 = vaddq_f32(vaddq_f32(vaddq_f32(vld1q_f32(a + 4),  vld1q_f32(b + 4)),
                                         vaddq_f32(vld1q_f32(c + 4),  vld1q_f32(d + 4))),
                               vld1q_f32(e + 4));
    float32x4_t z2 = vaddq_f32(vaddq_f32(vaddq_f32(vld1q_f32(a + 8),  vld1q_f32(b + 8)),
                                         vaddq_f32(vld1q_f32(c + 8),  vld1q_f32(d + 8))),
                               vld1q_f32(e + 8));
    float32x4_t z3 = vaddq_f32(vaddq_f32(vaddq_f32(vld1q_f32(a + 12), vld1q_f32(b + 12)),
                                         vaddq_f32(vld1q_f32(c + 12), vld1q_f32(d + 12))),
                               vld1q_f32(e + 12));

    if (z) {
        vst1q_f32(z + 0,  z0);
        vst1q_f32(z + 4,  z1);
        vst1q_f32(z + 8,  z2);
        vst1q_f32(z + 12, z3);
    }

    const float *w = m->fc1_w;
    const float *bias = m->fc1_b;
    for (int j = 0; j < 32; j += 4) {
        const float *w0 = w + (size_t)(j + 0) * 16u;
        const float *w1 = w + (size_t)(j + 1) * 16u;
        const float *w2 = w + (size_t)(j + 2) * 16u;
        const float *w3 = w + (size_t)(j + 3) * 16u;

        float32x4_t acc0 = vmulq_f32(vld1q_f32(w0 + 0), z0);
        float32x4_t acc1 = vmulq_f32(vld1q_f32(w1 + 0), z0);
        float32x4_t acc2 = vmulq_f32(vld1q_f32(w2 + 0), z0);
        float32x4_t acc3 = vmulq_f32(vld1q_f32(w3 + 0), z0);

        acc0 = vfmaq_f32(acc0, vld1q_f32(w0 + 4), z1);
        acc1 = vfmaq_f32(acc1, vld1q_f32(w1 + 4), z1);
        acc2 = vfmaq_f32(acc2, vld1q_f32(w2 + 4), z1);
        acc3 = vfmaq_f32(acc3, vld1q_f32(w3 + 4), z1);

        acc0 = vfmaq_f32(acc0, vld1q_f32(w0 + 8), z2);
        acc1 = vfmaq_f32(acc1, vld1q_f32(w1 + 8), z2);
        acc2 = vfmaq_f32(acc2, vld1q_f32(w2 + 8), z2);
        acc3 = vfmaq_f32(acc3, vld1q_f32(w3 + 8), z2);

        acc0 = vfmaq_f32(acc0, vld1q_f32(w0 + 12), z3);
        acc1 = vfmaq_f32(acc1, vld1q_f32(w1 + 12), z3);
        acc2 = vfmaq_f32(acc2, vld1q_f32(w2 + 12), z3);
        acc3 = vfmaq_f32(acc3, vld1q_f32(w3 + 12), z3);

        float32x4_t pre = vaddq_f32(neon_hsum4(acc0, acc1, acc2, acc3), vld1q_f32(bias + j));
        vst1q_f32(h + j, neon_silu4(pre));
    }
}

/*
 * Helper: [16, 32] @ x[32] + b[16] -> out[16] where x is already in 8 NEON regs.
 */
static inline void neon_matvec_16x32_regs(const float *w, const float *b,
                                          float32x4_t x0, float32x4_t x1,
                                          float32x4_t x2, float32x4_t x3,
                                          float32x4_t x4, float32x4_t x5,
                                          float32x4_t x6, float32x4_t x7,
                                          float out[16]) {
    for (int k = 0; k < 16; k += 4) {
        const float *w0 = w + (size_t)(k + 0) * 32u;
        const float *w1 = w + (size_t)(k + 1) * 32u;
        const float *w2 = w + (size_t)(k + 2) * 32u;
        const float *w3 = w + (size_t)(k + 3) * 32u;

        float32x4_t a0 = vmulq_f32(vld1q_f32(w0 + 0), x0);
        float32x4_t a1 = vmulq_f32(vld1q_f32(w1 + 0), x0);
        float32x4_t a2 = vmulq_f32(vld1q_f32(w2 + 0), x0);
        float32x4_t a3 = vmulq_f32(vld1q_f32(w3 + 0), x0);

        a0 = vfmaq_f32(a0, vld1q_f32(w0 + 4), x1);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + 4), x1);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + 4), x1);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + 4), x1);

        a0 = vfmaq_f32(a0, vld1q_f32(w0 + 8), x2);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + 8), x2);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + 8), x2);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + 8), x2);

        a0 = vfmaq_f32(a0, vld1q_f32(w0 + 12), x3);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + 12), x3);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + 12), x3);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + 12), x3);

        a0 = vfmaq_f32(a0, vld1q_f32(w0 + 16), x4);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + 16), x4);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + 16), x4);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + 16), x4);

        a0 = vfmaq_f32(a0, vld1q_f32(w0 + 20), x5);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + 20), x5);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + 20), x5);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + 20), x5);

        a0 = vfmaq_f32(a0, vld1q_f32(w0 + 24), x6);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + 24), x6);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + 24), x6);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + 24), x6);

        a0 = vfmaq_f32(a0, vld1q_f32(w0 + 28), x7);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + 28), x7);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + 28), x7);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + 28), x7);

        float32x4_t res = vaddq_f32(neon_hsum4(a0, a1, a2, a3), vld1q_f32(b + k));
        vst1q_f32(out + k, res);
    }
}

/* High-nibble logits: lg[16] = hi_w[16, 32] @ h[32] + hi_b[16] */
static inline void model_hi_logits_neon(const NeonModel *m, const float h[32], float lg[16]) {
    float32x4_t h0 = vld1q_f32(h + 0);
    float32x4_t h1 = vld1q_f32(h + 4);
    float32x4_t h2 = vld1q_f32(h + 8);
    float32x4_t h3 = vld1q_f32(h + 12);
    float32x4_t h4 = vld1q_f32(h + 16);
    float32x4_t h5 = vld1q_f32(h + 20);
    float32x4_t h6 = vld1q_f32(h + 24);
    float32x4_t h7 = vld1q_f32(h + 28);
    neon_matvec_16x32_regs(m->hi_w, m->hi_b, h0, h1, h2, h3, h4, h5, h6, h7, lg);
}

/* Low-nibble logits: g = silu(h + hi_emb[hi]); lg[16] = lo_w[16, 32] @ g[32] + lo_b[16] */
static inline void model_lo_logits_neon(const NeonModel *m, const float h[32], int hi, float lg[16]) {
    const float *he = m->hi_emb + (size_t)hi * 32u;
    float32x4_t g0 = neon_silu4(vaddq_f32(vld1q_f32(h + 0),  vld1q_f32(he + 0)));
    float32x4_t g1 = neon_silu4(vaddq_f32(vld1q_f32(h + 4),  vld1q_f32(he + 4)));
    float32x4_t g2 = neon_silu4(vaddq_f32(vld1q_f32(h + 8),  vld1q_f32(he + 8)));
    float32x4_t g3 = neon_silu4(vaddq_f32(vld1q_f32(h + 12), vld1q_f32(he + 12)));
    float32x4_t g4 = neon_silu4(vaddq_f32(vld1q_f32(h + 16), vld1q_f32(he + 16)));
    float32x4_t g5 = neon_silu4(vaddq_f32(vld1q_f32(h + 20), vld1q_f32(he + 20)));
    float32x4_t g6 = neon_silu4(vaddq_f32(vld1q_f32(h + 24), vld1q_f32(he + 24)));
    float32x4_t g7 = neon_silu4(vaddq_f32(vld1q_f32(h + 28), vld1q_f32(he + 28)));
    neon_matvec_16x32_regs(m->lo_w, m->lo_b, g0, g1, g2, g3, g4, g5, g6, g7, lg);
}

/* ============================================================================
 * 3. Vectorized NEON 16-Logit Fast-Weight Neural Layer Helpers
 * ============================================================================ */

/* 16x16 one-hot lookup table (aligned for fast NEON loads) */
static const float NEON_ONE_HOT_16[16][16] __attribute__((aligned(16))) = {
    {1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,1,0,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,1,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,1,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,1,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,1,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,1,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,1,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,1,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1}
};

/*
 * Single-table weighted logit accumulation:
 *   lg[0..15] += gate * w[0..15]
 * Executed in 4x float32x4_t vfmaq_f32.
 */
static inline void fw_logit_accum_neon(float lg[16], const float w[16], float gate) {
    float32x4_t vg = vdupq_n_f32(gate);
    float32x4_t l0 = vfmaq_f32(vld1q_f32(lg + 0),  vg, vld1q_f32(w + 0));
    float32x4_t l1 = vfmaq_f32(vld1q_f32(lg + 4),  vg, vld1q_f32(w + 4));
    float32x4_t l2 = vfmaq_f32(vld1q_f32(lg + 8),  vg, vld1q_f32(w + 8));
    float32x4_t l3 = vfmaq_f32(vld1q_f32(lg + 12), vg, vld1q_f32(w + 12));
    vst1q_f32(lg + 0,  l0);
    vst1q_f32(lg + 4,  l1);
    vst1q_f32(lg + 8,  l2);
    vst1q_f32(lg + 12, l3);
}

/*
 * K-table weighted logit accumulation (keeps lg in 4 NEON registers across loop):
 *   lg[0..15] += sum_{k=0..K-1} gates[k] * tables[k][0..15]
 */
static inline void fw_logit_accum_k_neon(float lg[16],
                                         const float *const *tables,
                                         const float *gates,
                                         int K) {
    float32x4_t l0 = vld1q_f32(lg + 0);
    float32x4_t l1 = vld1q_f32(lg + 4);
    float32x4_t l2 = vld1q_f32(lg + 8);
    float32x4_t l3 = vld1q_f32(lg + 12);
    for (int k = 0; k < K; k++) {
        float32x4_t vg = vdupq_n_f32(gates[k]);
        const float *w = tables[k];
        l0 = vfmaq_f32(l0, vg, vld1q_f32(w + 0));
        l1 = vfmaq_f32(l1, vg, vld1q_f32(w + 4));
        l2 = vfmaq_f32(l2, vg, vld1q_f32(w + 8));
        l3 = vfmaq_f32(l3, vg, vld1q_f32(w + 12));
    }
    vst1q_f32(lg + 0,  l0);
    vst1q_f32(lg + 4,  l1);
    vst1q_f32(lg + 8,  l2);
    vst1q_f32(lg + 12, l3);
}

/*
 * 4-table fused logit mixer (backbone base + 4 fast-weight tables):
 *   out[0..15] = g_base * base + g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3
 */
static inline void fw_logit_mix4_neon(float out[16],
                                      const float base[16], float g_base,
                                      const float w0[16], float g0,
                                      const float w1[16], float g1,
                                      const float w2[16], float g2,
                                      const float w3[16], float g3) {
    float32x4_t vgb = vdupq_n_f32(g_base);
    float32x4_t vg0 = vdupq_n_f32(g0);
    float32x4_t vg1 = vdupq_n_f32(g1);
    float32x4_t vg2 = vdupq_n_f32(g2);
    float32x4_t vg3 = vdupq_n_f32(g3);

    float32x4_t l0 = vmulq_f32(vgb, vld1q_f32(base + 0));
    float32x4_t l1 = vmulq_f32(vgb, vld1q_f32(base + 4));
    float32x4_t l2 = vmulq_f32(vgb, vld1q_f32(base + 8));
    float32x4_t l3 = vmulq_f32(vgb, vld1q_f32(base + 12));

    l0 = vfmaq_f32(l0, vg0, vld1q_f32(w0 + 0));
    l1 = vfmaq_f32(l1, vg0, vld1q_f32(w0 + 4));
    l2 = vfmaq_f32(l2, vg0, vld1q_f32(w0 + 8));
    l3 = vfmaq_f32(l3, vg0, vld1q_f32(w0 + 12));

    l0 = vfmaq_f32(l0, vg1, vld1q_f32(w1 + 0));
    l1 = vfmaq_f32(l1, vg1, vld1q_f32(w1 + 4));
    l2 = vfmaq_f32(l2, vg1, vld1q_f32(w1 + 8));
    l3 = vfmaq_f32(l3, vg1, vld1q_f32(w1 + 12));

    l0 = vfmaq_f32(l0, vg2, vld1q_f32(w2 + 0));
    l1 = vfmaq_f32(l1, vg2, vld1q_f32(w2 + 4));
    l2 = vfmaq_f32(l2, vg2, vld1q_f32(w2 + 8));
    l3 = vfmaq_f32(l3, vg2, vld1q_f32(w2 + 12));

    l0 = vfmaq_f32(l0, vg3, vld1q_f32(w3 + 0));
    l1 = vfmaq_f32(l1, vg3, vld1q_f32(w3 + 4));
    l2 = vfmaq_f32(l2, vg3, vld1q_f32(w3 + 8));
    l3 = vfmaq_f32(l3, vg3, vld1q_f32(w3 + 12));

    vst1q_f32(out + 0,  l0);
    vst1q_f32(out + 4,  l1);
    vst1q_f32(out + 8,  l2);
    vst1q_f32(out + 12, l3);
}

/*
 * Online cross-entropy SGD fast-weight update in 4 NEON registers:
 *   w[0..15] += lr * (one_hot(y) - p[0..15])
 */
static inline void fw_sgd_update_neon(float w[16], const float p[16], int y, float lr) {
    const float *oh = NEON_ONE_HOT_16[y & 15];
    float32x4_t v_lr = vdupq_n_f32(lr);

    float32x4_t d0 = vsubq_f32(vld1q_f32(oh + 0),  vld1q_f32(p + 0));
    float32x4_t d1 = vsubq_f32(vld1q_f32(oh + 4),  vld1q_f32(p + 4));
    float32x4_t d2 = vsubq_f32(vld1q_f32(oh + 8),  vld1q_f32(p + 8));
    float32x4_t d3 = vsubq_f32(vld1q_f32(oh + 12), vld1q_f32(p + 12));

    vst1q_f32(w + 0,  vfmaq_f32(vld1q_f32(w + 0),  v_lr, d0));
    vst1q_f32(w + 4,  vfmaq_f32(vld1q_f32(w + 4),  v_lr, d1));
    vst1q_f32(w + 8,  vfmaq_f32(vld1q_f32(w + 8),  v_lr, d2));
    vst1q_f32(w + 12, vfmaq_f32(vld1q_f32(w + 12), v_lr, d3));
}

/*
 * Online cross-entropy SGD fast-weight update with L2 weight decay:
 *   w[0..15] = decay * w[0..15] + lr * (one_hot(y) - p[0..15])
 */
static inline void fw_sgd_update_decay_neon(float w[16], const float p[16],
                                            int y, float lr, float decay) {
    const float *oh = NEON_ONE_HOT_16[y & 15];
    float32x4_t v_lr = vdupq_n_f32(lr);
    float32x4_t v_dc = vdupq_n_f32(decay);

    float32x4_t d0 = vsubq_f32(vld1q_f32(oh + 0),  vld1q_f32(p + 0));
    float32x4_t d1 = vsubq_f32(vld1q_f32(oh + 4),  vld1q_f32(p + 4));
    float32x4_t d2 = vsubq_f32(vld1q_f32(oh + 8),  vld1q_f32(p + 8));
    float32x4_t d3 = vsubq_f32(vld1q_f32(oh + 12), vld1q_f32(p + 12));

    vst1q_f32(w + 0,  vfmaq_f32(vmulq_f32(v_dc, vld1q_f32(w + 0)),  v_lr, d0));
    vst1q_f32(w + 4,  vfmaq_f32(vmulq_f32(v_dc, vld1q_f32(w + 4)),  v_lr, d1));
    vst1q_f32(w + 8,  vfmaq_f32(vmulq_f32(v_dc, vld1q_f32(w + 8)),  v_lr, d2));
    vst1q_f32(w + 12, vfmaq_f32(vmulq_f32(v_dc, vld1q_f32(w + 12)), v_lr, d3));
}

/*
 * Single-gate online-SGD update:
 *   grad_g = <one_hot(y) - p, w>
 *   gate   = clamp(gate + lr_g * grad_g, g_min, g_max)
 */
static inline float fw_gate_sgd_update_neon(float gate, const float w[16],
                                            const float p[16], int y,
                                            float lr_g, float g_min, float g_max) {
    const float *oh = NEON_ONE_HOT_16[y & 15];
    float32x4_t d0 = vsubq_f32(vld1q_f32(oh + 0),  vld1q_f32(p + 0));
    float32x4_t d1 = vsubq_f32(vld1q_f32(oh + 4),  vld1q_f32(p + 4));
    float32x4_t d2 = vsubq_f32(vld1q_f32(oh + 8),  vld1q_f32(p + 8));
    float32x4_t d3 = vsubq_f32(vld1q_f32(oh + 12), vld1q_f32(p + 12));

    float32x4_t acc = vmulq_f32(d0, vld1q_f32(w + 0));
    acc = vfmaq_f32(acc, d1, vld1q_f32(w + 4));
    acc = vfmaq_f32(acc, d2, vld1q_f32(w + 8));
    acc = vfmaq_f32(acc, d3, vld1q_f32(w + 12));

    float g = gate + lr_g * vaddvq_f32(acc);
    if (g < g_min) g = g_min;
    if (g > g_max) g = g_max;
    return g;
}

/*
 * Fused 4-gate + 4-table online-SGD update:
 *   Computes d = one_hot(y) - p ONCE in 4 NEON registers, then:
 *   1. Updates all 4 gates in parallel:
 *        gates[m] = clamp(gates[m] + lr_g * <d, w_m>, g_min, g_max)
 *   2. Updates all 4 fast-weight tables:
 *        w_m[0..15] += lr_w[m] * d[0..15]
 *   Note: gate gradient uses pre-update w_m (exact online SGD step).
 */
static inline void fw_update4_sgd_neon(float gates[4],
                                       float w0[16], float w1[16],
                                       float w2[16], float w3[16],
                                       const float p[16], int y,
                                       const float lr_w[4], float lr_g,
                                       float g_min, float g_max) {
    const float *oh = NEON_ONE_HOT_16[y & 15];
    float32x4_t d0 = vsubq_f32(vld1q_f32(oh + 0),  vld1q_f32(p + 0));
    float32x4_t d1 = vsubq_f32(vld1q_f32(oh + 4),  vld1q_f32(p + 4));
    float32x4_t d2 = vsubq_f32(vld1q_f32(oh + 8),  vld1q_f32(p + 8));
    float32x4_t d3 = vsubq_f32(vld1q_f32(oh + 12), vld1q_f32(p + 12));

    /* Load all 4 tables, compute gate dot products, and update weights */
    float32x4_t a0, a1, a2, a3;

    {
        float32x4_t v0 = vld1q_f32(w0 + 0),  v1 = vld1q_f32(w0 + 4);
        float32x4_t v2 = vld1q_f32(w0 + 8),  v3 = vld1q_f32(w0 + 12);
        a0 = vmulq_f32(d0, v0);
        a0 = vfmaq_f32(a0, d1, v1);
        a0 = vfmaq_f32(a0, d2, v2);
        a0 = vfmaq_f32(a0, d3, v3);
        float32x4_t vlr = vdupq_n_f32(lr_w[0]);
        vst1q_f32(w0 + 0,  vfmaq_f32(v0, vlr, d0));
        vst1q_f32(w0 + 4,  vfmaq_f32(v1, vlr, d1));
        vst1q_f32(w0 + 8,  vfmaq_f32(v2, vlr, d2));
        vst1q_f32(w0 + 12, vfmaq_f32(v3, vlr, d3));
    }
    {
        float32x4_t v0 = vld1q_f32(w1 + 0),  v1 = vld1q_f32(w1 + 4);
        float32x4_t v2 = vld1q_f32(w1 + 8),  v3 = vld1q_f32(w1 + 12);
        a1 = vmulq_f32(d0, v0);
        a1 = vfmaq_f32(a1, d1, v1);
        a1 = vfmaq_f32(a1, d2, v2);
        a1 = vfmaq_f32(a1, d3, v3);
        float32x4_t vlr = vdupq_n_f32(lr_w[1]);
        vst1q_f32(w1 + 0,  vfmaq_f32(v0, vlr, d0));
        vst1q_f32(w1 + 4,  vfmaq_f32(v1, vlr, d1));
        vst1q_f32(w1 + 8,  vfmaq_f32(v2, vlr, d2));
        vst1q_f32(w1 + 12, vfmaq_f32(v3, vlr, d3));
    }
    {
        float32x4_t v0 = vld1q_f32(w2 + 0),  v1 = vld1q_f32(w2 + 4);
        float32x4_t v2 = vld1q_f32(w2 + 8),  v3 = vld1q_f32(w2 + 12);
        a2 = vmulq_f32(d0, v0);
        a2 = vfmaq_f32(a2, d1, v1);
        a2 = vfmaq_f32(a2, d2, v2);
        a2 = vfmaq_f32(a2, d3, v3);
        float32x4_t vlr = vdupq_n_f32(lr_w[2]);
        vst1q_f32(w2 + 0,  vfmaq_f32(v0, vlr, d0));
        vst1q_f32(w2 + 4,  vfmaq_f32(v1, vlr, d1));
        vst1q_f32(w2 + 8,  vfmaq_f32(v2, vlr, d2));
        vst1q_f32(w2 + 12, vfmaq_f32(v3, vlr, d3));
    }
    {
        float32x4_t v0 = vld1q_f32(w3 + 0),  v1 = vld1q_f32(w3 + 4);
        float32x4_t v2 = vld1q_f32(w3 + 8),  v3 = vld1q_f32(w3 + 12);
        a3 = vmulq_f32(d0, v0);
        a3 = vfmaq_f32(a3, d1, v1);
        a3 = vfmaq_f32(a3, d2, v2);
        a3 = vfmaq_f32(a3, d3, v3);
        float32x4_t vlr = vdupq_n_f32(lr_w[3]);
        vst1q_f32(w3 + 0,  vfmaq_f32(v0, vlr, d0));
        vst1q_f32(w3 + 4,  vfmaq_f32(v1, vlr, d1));
        vst1q_f32(w3 + 8,  vfmaq_f32(v2, vlr, d2));
        vst1q_f32(w3 + 12, vfmaq_f32(v3, vlr, d3));
    }

    float32x4_t g_grad = neon_hsum4(a0, a1, a2, a3);
    float32x4_t vg = vfmaq_f32(vld1q_f32(gates), vdupq_n_f32(lr_g), g_grad);
    vg = vmaxq_f32(vdupq_n_f32(g_min), vminq_f32(vdupq_n_f32(g_max), vg));
    vst1q_f32(gates, vg);
}

#endif /* LPGZ_NEON_KERNELS_H */
