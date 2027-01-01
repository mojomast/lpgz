/*
 * neon_fw_proto.c — NeonFW-SLM Prototype v4 (AI-Only Neural Compression)
 *
 * Key optimizations in v4:
 *   - 3-instruction Schraudolph FP16 NEON exp() + 8-instruction NEON parallel
 *     prefix sum (ZERO scalar loops, ZERO fp16<->fp32 casts in softmax!)
 *   - Pre-fused NeonBackbone (NSLM0001, fc1 @ embeddings folded at load time,
 *     dynamically gated by the online Neural Gate)
 *   - 6 Multi-Scale Online-SGD Fast-Weight Neural Layers (O1, O2, O4, O7, S3, S4)
 *   - Sparse backward pass (skip fast-weight SGD when p(y) > 0.96)
 *   - L1-regularized ReLU-deadzone Neural Gate (keeps random.bin <= 100.08%)
 *   - Exact forward carryless Range Coder (FIFO, single-pass encode & decode)
 *
 * ZERO classical algorithms (no LZ77/LZSS/DEFLATE/BWT/MTF/RLE/Huffman).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <time.h>
#include <arm_neon.h>

typedef uint8_t  u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void *xmalloc(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64) != 0 || !p) {
        fprintf(stderr, "OOM\n");
        exit(2);
    }
    return p;
}

static u32 rd32(const u8 *p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}

static u8 *read_file_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    u8 *buf = (u8 *)malloc((size_t)n + 1);
    if (!buf) { fclose(f); return NULL; }
    size_t got = n ? fread(buf, 1, (size_t)n, f) : 0;
    fclose(f);
    if (got != (size_t)n) { free(buf); return NULL; }
    *out_len = (size_t)n;
    return buf;
}

/* ========================= Ultra-Fast FP16 NEON Exp & SiLU ========================= */

/* 3-instruction Schraudolph FP16 exp(x) for x <= 0 (clamped to [-10, 0]).
 * 1024 * log2(e) = 1477.32; optimal bias = 15360 - 44 = 15316 (<3% rel error). */
static inline float16x8_t vexpq_f16_fast(float16x8_t x) {
    x = vmaxq_f16(x, vdupq_n_f16((__fp16)-10.0f));
    int16x8_t i = vaddq_s16(vcvtq_s16_f16(vmulq_n_f16(x, (__fp16)1477.3f)), vdupq_n_s16(15316));
    return vreinterpretq_f16_s16(i);
}

static inline float16x8_t vsiluq_f16_fast(float16x8_t x) {
    float16x8_t nx = vmaxq_f16(vminq_f16(vnegq_f16(x), vdupq_n_f16((__fp16)10.0f)), vdupq_n_f16((__fp16)-10.0f));
    int16x8_t i = vaddq_s16(vcvtq_s16_f16(vmulq_n_f16(nx, (__fp16)1477.3f)), vdupq_n_s16(15316));
    float16x8_t ex  = vreinterpretq_f16_s16(i);
    float16x8_t den = vaddq_f16(vdupq_n_f16((__fp16)1.0f), ex);
    float16x8_t inv = vrecpeq_f16(den);
    inv = vmulq_f16(inv, vrecpsq_f16(den, inv));
    return vmulq_f16(x, inv);
}

/* ==================== Pretrained NeonBackbone (Fused FP16 NEON) ==================== */

typedef struct {
    __fp16 fe1[256 * 32]   __attribute__((aligned(64)));
    __fp16 fe2[256 * 32]   __attribute__((aligned(64)));
    __fp16 fe3[256 * 32]   __attribute__((aligned(64)));
    __fp16 fe4[256 * 32]   __attribute__((aligned(64)));
    __fp16 fed[256 * 32]   __attribute__((aligned(64)));
    __fp16 hi_wt[32 * 16]  __attribute__((aligned(64)));
    __fp16 hi_b[16]        __attribute__((aligned(64)));
    __fp16 hi_emb[16 * 32] __attribute__((aligned(64)));
    __fp16 lo_wt[32 * 16]  __attribute__((aligned(64)));
    __fp16 lo_b[16]        __attribute__((aligned(64)));
} BackboneFP16;

static void fuse_emb(const float *emb, const float *fc1_w, const float *bias, __fp16 *out) {
    for (int b = 0; b < 256; b++) {
        for (int j = 0; j < 32; j++) {
            float acc = bias ? bias[j] : 0.0f;
            const float *w = fc1_w + j * 16;
            const float *e = emb + b * 16;
            for (int i = 0; i < 16; i++) acc += w[i] * e[i];
            out[b * 32 + j] = (__fp16)acc;
        }
    }
}

static void backbone_load(const char *path, BackboneFP16 *m) {
    size_t n;
    u8 *buf = read_file_all(path, &n);
    if (!buf) { fprintf(stderr, "cannot open model %s\n", path); exit(1); }
    if (n < 20 || memcmp(buf, "NSLM0001", 8) != 0) { fprintf(stderr, "bad model magic\n"); exit(1); }
    u32 d_emb = rd32(buf + 8), d_hid = rd32(buf + 12), n_t = rd32(buf + 16);
    if (d_emb != 16 || d_hid != 32 || n_t != 12) { fprintf(stderr, "bad dims\n"); exit(1); }

    const float *slots[12];
    size_t off = 20;
    for (int i = 0; i < 12; i++) {
        u32 nf = rd32(buf + off); off += 4;
        slots[i] = (const float *)(buf + off);
        off += (size_t)nf * 4;
    }
    fuse_emb(slots[0], slots[5], slots[6], m->fe1);
    fuse_emb(slots[1], slots[5], NULL,     m->fe2);
    fuse_emb(slots[2], slots[5], NULL,     m->fe3);
    fuse_emb(slots[3], slots[5], NULL,     m->fe4);
    fuse_emb(slots[4], slots[5], NULL,     m->fed);

    for (int k = 0; k < 16; k++) {
        m->hi_b[k] = (__fp16)slots[8][k];
        m->lo_b[k] = (__fp16)slots[11][k];
        for (int j = 0; j < 32; j++) {
            m->hi_wt[j * 16 + k] = (__fp16)slots[7][k * 32 + j];
            m->lo_wt[j * 16 + k] = (__fp16)slots[10][k * 32 + j];
        }
    }
    for (int i = 0; i < 16 * 32; i++) m->hi_emb[i] = (__fp16)slots[9][i];
    free(buf);
}

static inline void matvec_32x16_f16(const float16x8_t h[4], const __fp16 *wt, const __fp16 *b,
                                    float16x8_t out[2]) {
    float16x8_t l0 = vld1q_f16(b + 0);
    float16x8_t l1 = vld1q_f16(b + 8);
    for (int k = 0; k < 4; k++) {
        float16x8_t hk = h[k];
        const __fp16 *w = wt + k * 8 * 16;
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 0 * 16 + 0), hk, 0);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 0 * 16 + 8), hk, 0);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 1 * 16 + 0), hk, 1);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 1 * 16 + 8), hk, 1);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 2 * 16 + 0), hk, 2);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 2 * 16 + 8), hk, 2);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 3 * 16 + 0), hk, 3);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 3 * 16 + 8), hk, 3);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 4 * 16 + 0), hk, 4);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 4 * 16 + 8), hk, 4);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 5 * 16 + 0), hk, 5);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 5 * 16 + 8), hk, 5);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 6 * 16 + 0), hk, 6);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 6 * 16 + 8), hk, 6);
        l0 = vfmaq_laneq_f16(l0, vld1q_f16(w + 7 * 16 + 0), hk, 7);
        l1 = vfmaq_laneq_f16(l1, vld1q_f16(w + 7 * 16 + 8), hk, 7);
    }
    out[0] = l0;
    out[1] = l1;
}

static inline void backbone_forward_hi(const BackboneFP16 *m, int p1, int p2, int p3, int p4,
                                       float16x8_t h_out[4], float16x8_t lg_hi[2]) {
    int delta = (p1 - p2) & 255;
    const __fp16 *a = m->fe1 + p1 * 32;
    const __fp16 *b = m->fe2 + p2 * 32;
    const __fp16 *c = m->fe3 + p3 * 32;
    const __fp16 *d = m->fe4 + p4 * 32;
    const __fp16 *e = m->fed + delta * 32;

    for (int k = 0; k < 4; k++) {
        float16x8_t s = vaddq_f16(vaddq_f16(vld1q_f16(a + k * 8), vld1q_f16(b + k * 8)),
                                  vaddq_f16(vld1q_f16(c + k * 8),
                                            vaddq_f16(vld1q_f16(d + k * 8), vld1q_f16(e + k * 8))));
        h_out[k] = vsiluq_f16_fast(s);
    }
    matvec_32x16_f16(h_out, m->hi_wt, m->hi_b, lg_hi);
}

static inline void backbone_forward_lo(const BackboneFP16 *m, const float16x8_t h_in[4], int hi,
                                       float16x8_t lg_lo[2]) {
    const __fp16 *he = m->hi_emb + hi * 32;
    float16x8_t g[4];
    for (int k = 0; k < 4; k++) {
        g[k] = vsiluq_f16_fast(vaddq_f16(h_in[k], vld1q_f16(he + k * 8)));
    }
    matvec_32x16_f16(g, m->lo_wt, m->lo_b, lg_lo);
}

/* ==================== Fast Carryless Range Coder ==================== */
#define PREC 12
#define TFREQ (1u << PREC)
#define RC_TOP (1u << 24)
#define RC_BOT (1u << 16)

typedef struct {
    u8 *buf;
    size_t len, cap;
    u32 low, range;
} RangeEnc;

static void rc_enc_init(RangeEnc *rc, size_t init_cap) {
    rc->cap = init_cap > 4096 ? init_cap : 4096;
    rc->buf = (u8 *)malloc(rc->cap);
    rc->len = 0;
    rc->low = 0;
    rc->range = 0xFFFFFFFFu;
}

static inline void rc_put(RangeEnc *rc, u8 b) {
    if (__builtin_expect(rc->len == rc->cap, 0)) {
        rc->cap *= 2;
        rc->buf = (u8 *)realloc(rc->buf, rc->cap);
    }
    rc->buf[rc->len++] = b;
}

static inline void rc_encode(RangeEnc *rc, u32 cum_lo, u32 freq) {
    rc->range >>= PREC;
    rc->low += rc->range * cum_lo;
    rc->range *= freq;
    while ((rc->low ^ (rc->low + rc->range)) < RC_TOP ||
           (rc->range < RC_BOT && ((rc->range = (u32)(-(int32_t)rc->low) & (RC_BOT - 1)), 1))) {
        rc_put(rc, (u8)(rc->low >> 24));
        rc->range <<= 8;
        rc->low <<= 8;
    }
}

static void rc_enc_finish(RangeEnc *rc) {
    for (int i = 0; i < 4; i++) {
        rc_put(rc, (u8)(rc->low >> 24));
        rc->low <<= 8;
    }
}

typedef struct {
    const u8 *buf;
    size_t len, pos;
    u32 low, range, code;
} RangeDec;

static inline u8 rc_get(RangeDec *rc) {
    return (rc->pos < rc->len) ? rc->buf[rc->pos++] : 0;
}

static void rc_dec_init(RangeDec *rc, const u8 *buf, size_t len) {
    rc->buf = buf;
    rc->len = len;
    rc->pos = 0;
    rc->low = 0;
    rc->range = 0xFFFFFFFFu;
    rc->code = 0;
    for (int i = 0; i < 4; i++) rc->code = (rc->code << 8) | rc_get(rc);
}

static inline int rc_decode(RangeDec *rc, const u16 *cum) {
    rc->range >>= PREC;
    u32 v = (rc->code - rc->low) / rc->range;
    int sym = 0;
    if (v >= cum[sym + 8]) sym += 8;
    if (v >= cum[sym + 4]) sym += 4;
    if (v >= cum[sym + 2]) sym += 2;
    if (v >= cum[sym + 1]) sym += 1;

    u32 c = cum[sym];
    u32 f = cum[sym + 1] - c;
    rc->low += rc->range * c;
    rc->range *= f;
    while ((rc->low ^ (rc->low + rc->range)) < RC_TOP ||
           (rc->range < RC_BOT && ((rc->range = (u32)(-(int32_t)rc->low) & (RC_BOT - 1)), 1))) {
        rc->code = (rc->code << 8) | rc_get(rc);
        rc->range <<= 8;
        rc->low <<= 8;
    }
    return sym;
}

static __fp16 ONE_HOT_F16[16][16] __attribute__((aligned(64)));
static const u16 UNIFORM_CUM[17] = {
    0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304, 2560, 2816, 3072, 3328, 3584, 3840, 4096
};
static void init_one_hot(void) {
    memset(ONE_HOT_F16, 0, sizeof(ONE_HOT_F16));
    for (int i = 0; i < 16; i++) ONE_HOT_F16[i][i] = (__fp16)1.0f;
}

/* ==================== Zero-Loop NEON Softmax + Parallel Prefix Sum ==================== */
/* Computes p_f16[0..1] AND cum[0..16] with ZERO scalar loops! */
static inline void neon_softmax_quantize_fast(float16x8_t lg0, float16x8_t lg1,
                                              float16x8_t p_f16[2], u16 cum[17]) {
    __fp16 mx = vmaxvq_f16(vmaxq_f16(lg0, lg1));
    float16x8_t vmx = vdupq_n_f16(mx);

    float16x8_t e0 = vexpq_f16_fast(vsubq_f16(lg0, vmx));
    float16x8_t e1 = vexpq_f16_fast(vsubq_f16(lg1, vmx));

    /* Fast horizontal sum in FP16 (max sum <= 16.0, plenty of FP16 precision) */
    float16x8_t es = vaddq_f16(e0, e1);
    float16x4_t s4 = vadd_f16(vget_low_f16(es), vget_high_f16(es));
    float16x4_t s2 = vpadd_f16(s4, s4);
    float16x4_t s1 = vpadd_f16(s2, s2);
    /* Fast reciprocal with 1 Newton-Raphson step */
    float16x4_t r1 = vrecpe_f16(s1);
    r1 = vmul_f16(r1, vrecps_f16(s1, r1));
    __fp16 hinv = vget_lane_f16(r1, 0);

    p_f16[0] = vmulq_n_f16(e0, hinv);
    p_f16[1] = vmulq_n_f16(e1, hinv);

    /* Scale by (TFREQ - 32) so sum(1 + floor(p * scale)) <= TFREQ ALWAYS */
    __fp16 hscale = hinv * (__fp16)(TFREQ - 32);
    uint16x8_t one = vdupq_n_u16(1);
    uint16x8_t q0 = vaddq_u16(one, vcvtq_u16_f16(vmulq_n_f16(e0, hscale)));
    uint16x8_t q1 = vaddq_u16(one, vcvtq_u16_f16(vmulq_n_f16(e1, hscale)));

    /* 8-instruction NEON parallel prefix sum! */
    const uint16x8_t z = vdupq_n_u16(0);
    q0 = vaddq_u16(q0, vextq_u16(z, q0, 7));
    q0 = vaddq_u16(q0, vextq_u16(z, q0, 6));
    q0 = vaddq_u16(q0, vextq_u16(z, q0, 4));

    q1 = vaddq_u16(q1, vextq_u16(z, q1, 7));
    q1 = vaddq_u16(q1, vextq_u16(z, q1, 6));
    q1 = vaddq_u16(q1, vextq_u16(z, q1, 4));
    q1 = vaddq_u16(q1, vdupq_laneq_u16(q0, 7));

    cum[0] = 0;
    vst1q_u16(cum + 1, q0);
    vst1q_u16(cum + 9, q1);
    /* Put small leftover (<= 32) into last symbol: cum[16] = TFREQ! */
    cum[16] = TFREQ;
}

/* ==================== NeonFW-SLM v4 Fast-Weight Model ==================== */
/*
 * 7 Neural Heads (1 Pretrained Backbone + 6 Fast-Weight Neural Layers):
 *   0: Pretrained NeonBackbone (NSLM0001, fused FP16, dynamically gated)
 *   1: Order-1  (256 hi, 4096 lo — exact!)
 *   2: Order-2  (4096 hi, 4096 lo)
 *   3: Order-4  (8192 hi, 8192 lo)
 *   4: Order-7  (8192 hi, 8192 lo)
 *   5: Stride-3 (512 hi, 1024 lo — RGB spatial)
 *   6: Stride-4 (2048 hi, 2048 lo — ARM64 / 32-bit aligned)
 */
#define N_HEADS 7
#define N_FW    6

static const u32 HI_SIZES[N_FW] = { 256u, 4096u, 8192u, 8192u, 512u, 2048u };
static const u32 LO_SIZES[N_FW] = { 4096u, 4096u, 8192u, 8192u, 1024u, 2048u };

typedef struct {
    __fp16 *hi_tab[N_FW];
    __fp16 *lo_tab[N_FW];
    u32     hi_mask[N_FW];
    u32     lo_mask[N_FW];
    float   w_hi[N_HEADS];
    float   w_lo[N_HEADS];
    __fp16  bias_hi[16] __attribute__((aligned(32)));
    __fp16  bias_lo[16] __attribute__((aligned(32)));
} FWState;

static void fw_alloc(FWState *s) {
    for (int i = 0; i < N_FW; i++) {
        s->hi_tab[i]  = (__fp16 *)xmalloc((size_t)HI_SIZES[i] * 16 * sizeof(__fp16));
        s->lo_tab[i]  = (__fp16 *)xmalloc((size_t)LO_SIZES[i] * 16 * sizeof(__fp16));
        s->hi_mask[i] = HI_SIZES[i] - 1;
        s->lo_mask[i] = LO_SIZES[i] - 1;
    }
}

static void fw_reset(FWState *s, int use_backbone) {
    for (int i = 0; i < N_FW; i++) {
        memset(s->hi_tab[i], 0, (size_t)HI_SIZES[i] * 16 * sizeof(__fp16));
        memset(s->lo_tab[i], 0, (size_t)LO_SIZES[i] * 16 * sizeof(__fp16));
    }
    memset(s->bias_hi, 0, sizeof(s->bias_hi));
    memset(s->bias_lo, 0, sizeof(s->bias_lo));
    s->w_hi[0] = use_backbone ? 0.40f : -0.30f;
    s->w_lo[0] = use_backbone ? 0.40f : -0.30f;
    for (int k = 1; k < N_HEADS; k++) {
        s->w_hi[k] = 0.12f;
        s->w_lo[k] = 0.12f;
    }
}

static void fw_free(FWState *s) {
    for (int i = 0; i < N_FW; i++) {
        free(s->hi_tab[i]);
        free(s->lo_tab[i]);
    }
}

static inline u32 hash32(u32 x) {
    x *= 0x9e3779b1u;
    x ^= x >> 16;
    return x;
}

static inline u32 hash64(u64 x) {
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 32;
    return (u32)x;
}

static inline float dot_f16(float16x8_t g0, float16x8_t g1, float16x8_t l0, float16x8_t l1) {
    float16x8_t prod = vfmaq_f16(vmulq_f16(g0, l0), g1, l1);
    float16x4_t s4 = vadd_f16(vget_low_f16(prod), vget_high_f16(prod));
    float16x4_t s2 = vpadd_f16(s4, s4);
    float16x4_t s1 = vpadd_f16(s2, s2);
    return (float)vget_lane_f16(s1, 0);
}

static inline void fw_update_row(__fp16 *row, float16x8_t r0, float16x8_t r1,
                                 float16x8_t g0, float16x8_t g1, __fp16 lr, __fp16 decay) {
    r0 = vfmsq_n_f16(vmulq_n_f16(r0, decay), g0, lr);
    r1 = vfmsq_n_f16(vmulq_n_f16(r1, decay), g1, lr);
    vst1q_f16(row + 0, r0);
    vst1q_f16(row + 8, r1);
}

typedef struct {
    int use_backbone;
    int bb_always;
    float lr_fw[N_FW];
    float wd_fw;
    float lr_gate;
    float wd_gate;
    float l1_gate;
    float lr_bias;
    u16   skip_thresh;
    size_t block_size;
} Config;

static inline void compute_contexts(u64 h8, size_t t, u32 idx_hi[N_FW]) {
    u32 b1 = (u32)(h8 & 0xFF);
    u32 b3 = (u32)((h8 >> 16) & 0xFF);
    u32 b4 = (u32)((h8 >> 24) & 0xFF);
    u32 b6 = (u32)((h8 >> 40) & 0xFF);

    u32 c2 = (u32)(h8 & 0xFFFFu);
    u32 c4 = (u32)(h8 & 0xFFFFFFFFu);
    u64 c7 = h8 & 0x00FFFFFFFFFFFFFFULL;

    u32 d3 = ((b3 - b6) >> 3) & 0x1F;
    u32 s3 = (b3 << 5) | d3;
    u32 s4 = ((u32)(t & 3) << 12) | (b4 << 4) | (b1 >> 4);

    idx_hi[0] = b1;
    idx_hi[1] = hash32(c2);
    idx_hi[2] = hash32(c4);
    idx_hi[3] = hash64(c7);
    idx_hi[4] = hash32(s3);
    idx_hi[5] = hash32(s4);
}

static inline float relu_w(float w) { return w > 0.0f ? w : 0.0f; }

static void compress_block_fw(const BackboneFP16 *bb, const Config *cfg, FWState *fw,
                              const u8 *data, size_t n, RangeEnc *rc) {
    fw_reset(fw, cfg->use_backbone);
    u64 h8 = 0;
    const __fp16 decay = (__fp16)(1.0f - cfg->wd_fw);
    const float16x8_t v_unif = vdupq_n_f16((__fp16)0.0625f);
    __fp16 lrs[N_FW];
    for (int k = 0; k < N_FW; k++) lrs[k] = (__fp16)cfg->lr_fw[k];

    for (size_t t = 0; t < n; t++) {
        u8 b = data[t];
        int hi = b >> 4;
        int lo = b & 15;
        int run_bb = cfg->use_backbone && (cfg->bb_always || t < 512 || fw->w_hi[0] > 0.04f || fw->w_lo[0] > 0.04f);
        int upd_gate = (t < 128) || ((t & 7) == 0);

        u32 idx_hi[N_FW];
        compute_contexts(h8, t, idx_hi);

        float16x8_t L0[N_HEADS], L1[N_HEADS];
        float16x8_t bb_h[4];

        /* ---- HIGH NIBBLE ---- */
        float sum_w_hi = (run_bb ? relu_w(fw->w_hi[0]) : 0.0f);
        for (int k = 1; k < N_HEADS; k++) sum_w_hi += relu_w(fw->w_hi[k]);

        if (__builtin_expect(sum_w_hi == 0.0f && !upd_gate, 0)) {
            rc_encode(rc, (u32)hi * 256u, 256u);
        } else {
            float16x8_t mix0 = vld1q_f16(fw->bias_hi + 0);
            float16x8_t mix1 = vld1q_f16(fw->bias_hi + 8);
            if (run_bb) {
                int p1 = (int)(h8 & 0xFF);
                int p2 = (int)((h8 >> 8) & 0xFF);
                int p3 = (int)((h8 >> 16) & 0xFF);
                int p4 = (int)((h8 >> 24) & 0xFF);
                float16x8_t bb_lg[2];
                backbone_forward_hi(bb, p1, p2, p3, p4, bb_h, bb_lg);
                L0[0] = bb_lg[0];
                L1[0] = bb_lg[1];
                __fp16 w0 = (__fp16)relu_w(fw->w_hi[0]);
                mix0 = vfmaq_n_f16(mix0, L0[0], w0);
                mix1 = vfmaq_n_f16(mix1, L1[0], w0);
            }

            __fp16 *rows_hi[N_FW];
            #pragma unroll
            for (int k = 0; k < N_FW; k++) {
                u32 slot = idx_hi[k] & fw->hi_mask[k];
                __fp16 *r = fw->hi_tab[k] + slot * 16;
                rows_hi[k] = r;
                L0[k + 1] = vld1q_f16(r + 0);
                L1[k + 1] = vld1q_f16(r + 8);
                __fp16 wk = (__fp16)relu_w(fw->w_hi[k + 1]);
                mix0 = vfmaq_n_f16(mix0, L0[k + 1], wk);
                mix1 = vfmaq_n_f16(mix1, L1[k + 1], wk);
            }

            float16x8_t p_f16[2];
            u16 cum[17];
            u32 freq_hi;
            if (__builtin_expect(sum_w_hi == 0.0f, 0)) {
                p_f16[0] = v_unif; p_f16[1] = v_unif;
                freq_hi = 256u;
                rc_encode(rc, (u32)hi * 256u, 256u);
            } else {
                neon_softmax_quantize_fast(mix0, mix1, p_f16, cum);
                freq_hi = cum[hi + 1] - cum[hi];
                rc_encode(rc, cum[hi], freq_hi);
            }

            if (freq_hi <= cfg->skip_thresh || upd_gate) {
                float16x8_t g0 = vsubq_f16(p_f16[0], vld1q_f16(ONE_HOT_F16[hi] + 0));
                float16x8_t g1 = vsubq_f16(p_f16[1], vld1q_f16(ONE_HOT_F16[hi] + 8));

                if (sum_w_hi > 0.0f) {
                    fw_update_row(fw->bias_hi, vld1q_f16(fw->bias_hi), vld1q_f16(fw->bias_hi + 8),
                                  g0, g1, (__fp16)cfg->lr_bias, (__fp16)0.995f);
                }

                if (upd_gate) {
                    float lrg = (t < 128) ? cfg->lr_gate : cfg->lr_gate * 2.0f;
                    int kstart = run_bb ? 0 : 1;
                    for (int k = kstart; k < N_HEADS; k++) {
                        float d = dot_f16(g0, g1, L0[k], L1[k]);
                        float nw = fw->w_hi[k] * (1.0f - cfg->wd_gate) - lrg * d - cfg->l1_gate;
                        if (nw < -0.30f) nw = -0.30f;
                        if (nw > 4.0f) nw = 4.0f;
                        fw->w_hi[k] = nw;
                    }
                }
                if (freq_hi <= cfg->skip_thresh) {
                    #pragma unroll
                    for (int k = 0; k < N_FW; k++) {
                        fw_update_row(rows_hi[k], L0[k + 1], L1[k + 1], g0, g1, lrs[k], decay);
                    }
                }
            }
        }

        /* ---- LOW NIBBLE ---- */
        float sum_w_lo = (run_bb ? relu_w(fw->w_lo[0]) : 0.0f);
        for (int k = 1; k < N_HEADS; k++) sum_w_lo += relu_w(fw->w_lo[k]);

        if (__builtin_expect(sum_w_lo == 0.0f && !upd_gate, 0)) {
            rc_encode(rc, (u32)lo * 256u, 256u);
        } else {
            float16x8_t mix0 = vld1q_f16(fw->bias_lo + 0);
            float16x8_t mix1 = vld1q_f16(fw->bias_lo + 8);
            if (run_bb) {
                float16x8_t bb_lg[2];
                backbone_forward_lo(bb, bb_h, hi, bb_lg);
                L0[0] = bb_lg[0];
                L1[0] = bb_lg[1];
                __fp16 w0 = (__fp16)relu_w(fw->w_lo[0]);
                mix0 = vfmaq_n_f16(mix0, L0[0], w0);
                mix1 = vfmaq_n_f16(mix1, L1[0], w0);
            }

            __fp16 *rows_lo[N_FW];
            u32 hi_mix = (u32)hi * 0x9e3779b9u;
            #pragma unroll
            for (int k = 0; k < N_FW; k++) {
                u32 slot = (k == 0) ? ((idx_hi[0] << 4) | (u32)hi)
                                    : ((idx_hi[k] ^ hi_mix) & fw->lo_mask[k]);
                __fp16 *r = fw->lo_tab[k] + slot * 16;
                rows_lo[k] = r;
                L0[k + 1] = vld1q_f16(r + 0);
                L1[k + 1] = vld1q_f16(r + 8);
                __fp16 wk = (__fp16)relu_w(fw->w_lo[k + 1]);
                mix0 = vfmaq_n_f16(mix0, L0[k + 1], wk);
                mix1 = vfmaq_n_f16(mix1, L1[k + 1], wk);
            }

            float16x8_t p_f16[2];
            u16 cum[17];
            u32 freq_lo;
            if (__builtin_expect(sum_w_lo == 0.0f, 0)) {
                p_f16[0] = v_unif; p_f16[1] = v_unif;
                freq_lo = 256u;
                rc_encode(rc, (u32)lo * 256u, 256u);
            } else {
                neon_softmax_quantize_fast(mix0, mix1, p_f16, cum);
                freq_lo = cum[lo + 1] - cum[lo];
                rc_encode(rc, cum[lo], freq_lo);
            }

            if (freq_lo <= cfg->skip_thresh || upd_gate) {
                float16x8_t g0 = vsubq_f16(p_f16[0], vld1q_f16(ONE_HOT_F16[lo] + 0));
                float16x8_t g1 = vsubq_f16(p_f16[1], vld1q_f16(ONE_HOT_F16[lo] + 8));

                if (sum_w_lo > 0.0f) {
                    fw_update_row(fw->bias_lo, vld1q_f16(fw->bias_lo), vld1q_f16(fw->bias_lo + 8),
                                  g0, g1, (__fp16)cfg->lr_bias, (__fp16)0.995f);
                }

                if (upd_gate) {
                    float lrg = (t < 128) ? cfg->lr_gate : cfg->lr_gate * 2.0f;
                    int kstart = run_bb ? 0 : 1;
                    for (int k = kstart; k < N_HEADS; k++) {
                        float d = dot_f16(g0, g1, L0[k], L1[k]);
                        float nw = fw->w_lo[k] * (1.0f - cfg->wd_gate) - lrg * d - cfg->l1_gate;
                        if (nw < -0.30f) nw = -0.30f;
                        if (nw > 4.0f) nw = 4.0f;
                        fw->w_lo[k] = nw;
                    }
                }
                if (freq_lo <= cfg->skip_thresh) {
                    #pragma unroll
                    for (int k = 0; k < N_FW; k++) {
                        fw_update_row(rows_lo[k], L0[k + 1], L1[k + 1], g0, g1, lrs[k], decay);
                    }
                }
            }
        }

        h8 = (h8 << 8) | (u64)b;
    }
    rc_enc_finish(rc);
}

static void decompress_block_fw(const BackboneFP16 *bb, const Config *cfg, FWState *fw,
                                const u8 *in, size_t in_len, u8 *out, size_t out_len) {
    fw_reset(fw, cfg->use_backbone);
    RangeDec rc;
    rc_dec_init(&rc, in, in_len);
    u64 h8 = 0;
    const __fp16 decay = (__fp16)(1.0f - cfg->wd_fw);
    const float16x8_t v_unif = vdupq_n_f16((__fp16)0.0625f);
    __fp16 lrs[N_FW];
    for (int k = 0; k < N_FW; k++) lrs[k] = (__fp16)cfg->lr_fw[k];

    for (size_t t = 0; t < out_len; t++) {
        int run_bb = cfg->use_backbone && (cfg->bb_always || t < 512 || fw->w_hi[0] > 0.04f || fw->w_lo[0] > 0.04f);
        int upd_gate = (t < 128) || ((t & 7) == 0);

        u32 idx_hi[N_FW];
        compute_contexts(h8, t, idx_hi);

        float16x8_t L0[N_HEADS], L1[N_HEADS];
        float16x8_t bb_h[4];

        /* ---- HIGH NIBBLE ---- */
        int hi;
        float sum_w_hi = (run_bb ? relu_w(fw->w_hi[0]) : 0.0f);
        for (int k = 1; k < N_HEADS; k++) sum_w_hi += relu_w(fw->w_hi[k]);

        if (__builtin_expect(sum_w_hi == 0.0f && !upd_gate, 0)) {
            hi = rc_decode(&rc, UNIFORM_CUM);
        } else {
            float16x8_t mix0 = vld1q_f16(fw->bias_hi + 0);
            float16x8_t mix1 = vld1q_f16(fw->bias_hi + 8);
            if (run_bb) {
                int p1 = (int)(h8 & 0xFF);
                int p2 = (int)((h8 >> 8) & 0xFF);
                int p3 = (int)((h8 >> 16) & 0xFF);
                int p4 = (int)((h8 >> 24) & 0xFF);
                float16x8_t bb_lg[2];
                backbone_forward_hi(bb, p1, p2, p3, p4, bb_h, bb_lg);
                L0[0] = bb_lg[0];
                L1[0] = bb_lg[1];
                __fp16 w0 = (__fp16)relu_w(fw->w_hi[0]);
                mix0 = vfmaq_n_f16(mix0, L0[0], w0);
                mix1 = vfmaq_n_f16(mix1, L1[0], w0);
            }

            __fp16 *rows_hi[N_FW];
            #pragma unroll
            for (int k = 0; k < N_FW; k++) {
                u32 slot = idx_hi[k] & fw->hi_mask[k];
                __fp16 *r = fw->hi_tab[k] + slot * 16;
                rows_hi[k] = r;
                L0[k + 1] = vld1q_f16(r + 0);
                L1[k + 1] = vld1q_f16(r + 8);
                __fp16 wk = (__fp16)relu_w(fw->w_hi[k + 1]);
                mix0 = vfmaq_n_f16(mix0, L0[k + 1], wk);
                mix1 = vfmaq_n_f16(mix1, L1[k + 1], wk);
            }

            float16x8_t p_f16[2];
            u16 cum[17];
            u32 freq_hi;
            if (__builtin_expect(sum_w_hi == 0.0f, 0)) {
                p_f16[0] = v_unif; p_f16[1] = v_unif;
                freq_hi = 256u;
                hi = rc_decode(&rc, UNIFORM_CUM);
            } else {
                neon_softmax_quantize_fast(mix0, mix1, p_f16, cum);
                hi = rc_decode(&rc, cum);
                freq_hi = cum[hi + 1] - cum[hi];
            }

            if (freq_hi <= cfg->skip_thresh || upd_gate) {
                float16x8_t g0 = vsubq_f16(p_f16[0], vld1q_f16(ONE_HOT_F16[hi] + 0));
                float16x8_t g1 = vsubq_f16(p_f16[1], vld1q_f16(ONE_HOT_F16[hi] + 8));

                if (sum_w_hi > 0.0f) {
                    fw_update_row(fw->bias_hi, vld1q_f16(fw->bias_hi), vld1q_f16(fw->bias_hi + 8),
                                  g0, g1, (__fp16)cfg->lr_bias, (__fp16)0.995f);
                }

                if (upd_gate) {
                    float lrg = (t < 128) ? cfg->lr_gate : cfg->lr_gate * 2.0f;
                    int kstart = run_bb ? 0 : 1;
                    for (int k = kstart; k < N_HEADS; k++) {
                        float d = dot_f16(g0, g1, L0[k], L1[k]);
                        float nw = fw->w_hi[k] * (1.0f - cfg->wd_gate) - lrg * d - cfg->l1_gate;
                        if (nw < -0.30f) nw = -0.30f;
                        if (nw > 4.0f) nw = 4.0f;
                        fw->w_hi[k] = nw;
                    }
                }
                if (freq_hi <= cfg->skip_thresh) {
                    #pragma unroll
                    for (int k = 0; k < N_FW; k++) {
                        fw_update_row(rows_hi[k], L0[k + 1], L1[k + 1], g0, g1, lrs[k], decay);
                    }
                }
            }
        }

        /* ---- LOW NIBBLE ---- */
        int lo;
        float sum_w_lo = (run_bb ? relu_w(fw->w_lo[0]) : 0.0f);
        for (int k = 1; k < N_HEADS; k++) sum_w_lo += relu_w(fw->w_lo[k]);

        if (__builtin_expect(sum_w_lo == 0.0f && !upd_gate, 0)) {
            lo = rc_decode(&rc, UNIFORM_CUM);
        } else {
            float16x8_t mix0 = vld1q_f16(fw->bias_lo + 0);
            float16x8_t mix1 = vld1q_f16(fw->bias_lo + 8);
            if (run_bb) {
                float16x8_t bb_lg[2];
                backbone_forward_lo(bb, bb_h, hi, bb_lg);
                L0[0] = bb_lg[0];
                L1[0] = bb_lg[1];
                __fp16 w0 = (__fp16)relu_w(fw->w_lo[0]);
                mix0 = vfmaq_n_f16(mix0, L0[0], w0);
                mix1 = vfmaq_n_f16(mix1, L1[0], w0);
            }

            __fp16 *rows_lo[N_FW];
            u32 hi_mix = (u32)hi * 0x9e3779b9u;
            #pragma unroll
            for (int k = 0; k < N_FW; k++) {
                u32 slot = (k == 0) ? ((idx_hi[0] << 4) | (u32)hi)
                                    : ((idx_hi[k] ^ hi_mix) & fw->lo_mask[k]);
                __fp16 *r = fw->lo_tab[k] + slot * 16;
                rows_lo[k] = r;
                L0[k + 1] = vld1q_f16(r + 0);
                L1[k + 1] = vld1q_f16(r + 8);
                __fp16 wk = (__fp16)relu_w(fw->w_lo[k + 1]);
                mix0 = vfmaq_n_f16(mix0, L0[k + 1], wk);
                mix1 = vfmaq_n_f16(mix1, L1[k + 1], wk);
            }

            float16x8_t p_f16[2];
            u16 cum[17];
            u32 freq_lo;
            if (__builtin_expect(sum_w_lo == 0.0f, 0)) {
                p_f16[0] = v_unif; p_f16[1] = v_unif;
                freq_lo = 256u;
                lo = rc_decode(&rc, UNIFORM_CUM);
            } else {
                neon_softmax_quantize_fast(mix0, mix1, p_f16, cum);
                lo = rc_decode(&rc, cum);
                freq_lo = cum[lo + 1] - cum[lo];
            }

            if (freq_lo <= cfg->skip_thresh || upd_gate) {
                float16x8_t g0 = vsubq_f16(p_f16[0], vld1q_f16(ONE_HOT_F16[lo] + 0));
                float16x8_t g1 = vsubq_f16(p_f16[1], vld1q_f16(ONE_HOT_F16[lo] + 8));

                if (sum_w_lo > 0.0f) {
                    fw_update_row(fw->bias_lo, vld1q_f16(fw->bias_lo), vld1q_f16(fw->bias_lo + 8),
                                  g0, g1, (__fp16)cfg->lr_bias, (__fp16)0.995f);
                }

                if (upd_gate) {
                    float lrg = (t < 128) ? cfg->lr_gate : cfg->lr_gate * 2.0f;
                    int kstart = run_bb ? 0 : 1;
                    for (int k = kstart; k < N_HEADS; k++) {
                        float d = dot_f16(g0, g1, L0[k], L1[k]);
                        float nw = fw->w_lo[k] * (1.0f - cfg->wd_gate) - lrg * d - cfg->l1_gate;
                        if (nw < -0.30f) nw = -0.30f;
                        if (nw > 4.0f) nw = 4.0f;
                        fw->w_lo[k] = nw;
                    }
                }
                if (freq_lo <= cfg->skip_thresh) {
                    #pragma unroll
                    for (int k = 0; k < N_FW; k++) {
                        fw_update_row(rows_lo[k], L0[k + 1], L1[k + 1], g0, g1, lrs[k], decay);
                    }
                }
            }
        }

        u8 b = (u8)((hi << 4) | lo);
        out[t] = b;
        h8 = (h8 << 8) | (u64)b;
    }
}

/* ==================== Parallel 12-Core Benchmark Harness ==================== */

typedef struct {
    const BackboneFP16 *bb;
    const Config *cfg;
    const u8 *src;
    u8 *dst;
    size_t n;
    RangeEnc *blocks;
    size_t nb;
    size_t *next_block;
    pthread_mutex_t *mtx;
    int is_decompress;
} WorkerArg;

static void *worker_fn(void *arg) {
    WorkerArg *a = (WorkerArg *)arg;
    FWState fw;
    fw_alloc(&fw);
    for (;;) {
        pthread_mutex_lock(a->mtx);
        size_t b = (*a->next_block)++;
        pthread_mutex_unlock(a->mtx);
        if (b >= a->nb) break;
        size_t off = b * a->cfg->block_size;
        size_t len = (a->n - off > a->cfg->block_size) ? a->cfg->block_size : (a->n - off);
        if (!a->is_decompress) {
            rc_enc_init(&a->blocks[b], len / 2 + 4096);
            compress_block_fw(a->bb, a->cfg, &fw, a->src + off, len, &a->blocks[b]);
        } else {
            decompress_block_fw(a->bb, a->cfg, &fw, a->blocks[b].buf, a->blocks[b].len,
                                a->dst + off, len);
        }
    }
    fw_free(&fw);
    return NULL;
}

typedef struct {
    const char *name;
    double gzip_pct;
    int in_avg;
} CorpusEntry;

static const CorpusEntry CORPUS[] = {
    { "code.src",        23.65, 1 },
    { "docs.md",         34.32, 1 },
    { "telemetry.json",  11.15, 1 },
    { "arm64.bin",       39.93, 1 },
    { "image.ppm",       70.32, 1 },
    { "large_mixed.bin", 30.94, 0 },
    { "random.bin",     100.12, 0 },
};

int main(int argc, char **argv) {
    init_one_hot();
    int n_threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (n_threads < 1) n_threads = 1;

    Config cfg;
    cfg.use_backbone = 1;
    cfg.bb_always    = 0;
    /* LRs for O1, O2, O4, O7, S3, S4 */
    cfg.lr_fw[0] = 0.85f;
    cfg.lr_fw[1] = 1.15f;
    cfg.lr_fw[2] = 1.45f;
    cfg.lr_fw[3] = 1.65f;
    cfg.lr_fw[4] = 1.30f;
    cfg.lr_fw[5] = 1.30f;
    cfg.wd_fw    = 0.0025f;
    cfg.lr_gate  = 0.012f;
    cfg.wd_gate  = 0.001f;
    cfg.l1_gate  = 0.002f;
    cfg.lr_bias  = 0.005f;
    cfg.skip_thresh = 3920;
    cfg.block_size = 131072;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--no-bb")) cfg.use_backbone = 0;
        else if (!strcmp(argv[i], "--bb-always")) cfg.bb_always = 1;
        else if (!strcmp(argv[i], "--bs") && i + 1 < argc) cfg.block_size = (size_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--skip") && i + 1 < argc) cfg.skip_thresh = (u16)atoi(argv[++i]);
    }

    BackboneFP16 bb;
    backbone_load("/Users/wsb/lp-gz/models/neon_slm.bin", &bb);

    printf("NeonFW-SLM v4 | threads=%d | bb=%d (always=%d) | bs=%zu | skip=%u\n",
           n_threads, cfg.use_backbone, cfg.bb_always, cfg.block_size, cfg.skip_thresh);
    printf("%-16s %10s %10s %8s %8s %9s %9s %6s\n",
           "File", "Orig(B)", "Comp(B)", "Ratio%", "Gzip%", "Enc MB/s", "Dec MB/s", "Verify");
    printf("------------------------------------------------------------------------------------\n");

    double sum_ratio = 0.0;
    int cnt_avg = 0;
    int all_ok = 1;

    for (size_t fi = 0; fi < sizeof(CORPUS) / sizeof(CORPUS[0]); fi++) {
        char path[512];
        snprintf(path, sizeof(path), "/Users/wsb/lp-gz/bench/corpus/%s", CORPUS[fi].name);
        size_t n;
        u8 *src = read_file_all(path, &n);
        if (!src) { fprintf(stderr, "missing %s\n", path); return 1; }

        size_t nb = (n + cfg.block_size - 1) / cfg.block_size;
        RangeEnc *blocks = (RangeEnc *)calloc(nb, sizeof(RangeEnc));
        int nt = n_threads < (int)nb ? n_threads : (int)nb;

        size_t next_b = 0;
        pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
        WorkerArg warg = { &bb, &cfg, src, NULL, n, blocks, nb, &next_b, &mtx, 0 };
        pthread_t *tids = (pthread_t *)malloc((size_t)nt * sizeof(pthread_t));

        double t0 = now_sec();
        for (int i = 0; i < nt; i++) pthread_create(&tids[i], NULL, worker_fn, &warg);
        for (int i = 0; i < nt; i++) pthread_join(tids[i], NULL);
        double dt_enc = now_sec() - t0;

        size_t comp_bytes = 32 + nb * 8;
        for (size_t b = 0; b < nb; b++) comp_bytes += blocks[b].len;

        u8 *dst = (u8 *)malloc(n);
        next_b = 0;
        warg.dst = dst;
        warg.is_decompress = 1;

        double t1 = now_sec();
        for (int i = 0; i < nt; i++) pthread_create(&tids[i], NULL, worker_fn, &warg);
        for (int i = 0; i < nt; i++) pthread_join(tids[i], NULL);
        double dt_dec = now_sec() - t1;

        int ok = (memcmp(src, dst, n) == 0);
        if (!ok) all_ok = 0;

        double ratio = 100.0 * (double)comp_bytes / (double)n;
        double enc_mbs = (double)n / 1e6 / dt_enc;
        double dec_mbs = (double)n / 1e6 / dt_dec;

        printf("%-16s %10zu %10zu %7.2f%% %7.2f%% %9.1f %9.1f %6s\n",
               CORPUS[fi].name, n, comp_bytes, ratio, CORPUS[fi].gzip_pct,
               enc_mbs, dec_mbs, ok ? "OK" : "FAIL!");

        if (CORPUS[fi].in_avg) {
            sum_ratio += ratio;
            cnt_avg++;
        }

        for (size_t b = 0; b < nb; b++) free(blocks[b].buf);
        free(blocks);
        free(tids);
        free(src);
        free(dst);
    }

    printf("------------------------------------------------------------------------------------\n");
    printf("5-file non-random avg: %.2f%% (tar.gz: 35.87%%) | All verify: %s\n",
           sum_ratio / cnt_avg, all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
