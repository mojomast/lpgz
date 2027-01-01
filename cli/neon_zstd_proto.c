/*
 * neon_zstd_proto.c — L1/L2-cache-resident, 4-way interleaved ARM64 NEON
 * NeonFW-SLM prototype targeting zstd-class speed & <=25 MB PeakMem.
 *
 * 100% AI-ONLY neural compression:
 *   - Pretrained NSLM0001 backbone (models/neon_slm.bin) during cold-start warm-up
 *   - 4 L1/L2-cache-resident INT8 Fast-Weight Neural Layers (16 logits in ONE int8x16_t)
 *   - Online-SGD ReLU-deadzone Neural Gate with L1 regularization (auto-uniform on random)
 *   - Zero-loop FP16 NEON softmax + parallel prefix sum
 *   - 4-way lockstep interleaved streams per thread (4x ILP) + branchless NEON range decoder
 *
 * ZERO classical compression algorithms (no LZ77/DEFLATE/BWT/MTF/RLE/Huffman).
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

#define BLOCK_SIZE  131072u
#define PREC        12
#define TFREQ       (1u << PREC)
#define RC_TOP      (1u << 24)
#define RC_BOT      (1u << 16)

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
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "oom\n"); exit(2); }
    return p;
}

static void *xmalloc64(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64) != 0 || !p) {
        fprintf(stderr, "oom64\n");
        exit(2);
    }
    return p;
}

static u32 rd32(const u8 *p) {
    return (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
}
static void wr32(u8 *p, u32 v) {
    p[0] = (u8)v; p[1] = (u8)(v >> 8); p[2] = (u8)(v >> 16); p[3] = (u8)(v >> 24);
}

static u8 *read_file_all(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    u8 *buf = (u8 *)xmalloc((size_t)n);
    size_t got = n ? fread(buf, 1, (size_t)n, f) : 0;
    fclose(f);
    if (got != (size_t)n) { free(buf); return NULL; }
    *out_len = (size_t)n;
    return buf;
}

/* ========================= Ultra-Fast FP16 NEON Math ========================= */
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

/* ==================== Pretrained NeonBackbone (NSLM0001) ==================== */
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
} Model;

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

static Model *model_load(const char *path) {
    size_t n;
    u8 *buf = read_file_all(path, &n);
    if (!buf) { fprintf(stderr, "cannot open model %s\n", path); exit(1); }
    if (n < 20 || memcmp(buf, "NSLM0001", 8) != 0) { fprintf(stderr, "bad model\n"); exit(1); }
    const float *slots[12];
    size_t off = 20;
    for (int i = 0; i < 12; i++) {
        u32 nf = rd32(buf + off); off += 4;
        slots[i] = (const float *)(buf + off);
        off += (size_t)nf * 4;
    }
    Model *m = (Model *)xmalloc64(sizeof(Model));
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
    return m;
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

static inline void backbone_forward_hi(const Model *m, int p1, int p2, int p3, int p4,
                                       float16x8_t h_out[4], float16x8_t lg_hi[2]) {
    int delta = (p1 - p2) & 255;
    const __fp16 *a = m->fe1 + p1 * 32, *b = m->fe2 + p2 * 32,
                 *c = m->fe3 + p3 * 32, *d = m->fe4 + p4 * 32, *e = m->fed + delta * 32;
    for (int k = 0; k < 4; k++) {
        float16x8_t s = vaddq_f16(vaddq_f16(vld1q_f16(a + k * 8), vld1q_f16(b + k * 8)),
                                  vaddq_f16(vld1q_f16(c + k * 8),
                                            vaddq_f16(vld1q_f16(d + k * 8), vld1q_f16(e + k * 8))));
        h_out[k] = vsiluq_f16_fast(s);
    }
    matvec_32x16_f16(h_out, m->hi_wt, m->hi_b, lg_hi);
}

static inline void backbone_forward_lo(const Model *m, const float16x8_t h_in[4], int hi,
                                       float16x8_t lg_lo[2]) {
    const __fp16 *he = m->hi_emb + hi * 32;
    float16x8_t g[4];
    for (int k = 0; k < 4; k++) g[k] = vsiluq_f16_fast(vaddq_f16(h_in[k], vld1q_f16(he + k * 8)));
    matvec_32x16_f16(g, m->lo_wt, m->lo_b, lg_lo);
}

/* ==================== Fast Carryless Range Coder ==================== */
typedef struct { u8 *buf; size_t pos; u32 low, range; } RCEnc;

static inline void rc_enc_start(RCEnc *rc, u8 *buf) {
    rc->buf = buf; rc->pos = 0; rc->low = 0; rc->range = 0xFFFFFFFFu;
}

static inline void rc_encode(RCEnc *rc, u32 cum_lo, u32 freq) {
    rc->range >>= PREC;
    rc->low += rc->range * cum_lo;
    rc->range *= freq;
    while ((rc->low ^ (rc->low + rc->range)) < RC_TOP ||
           (rc->range < RC_BOT && ((rc->range = (u32)(-(int32_t)rc->low) & (RC_BOT - 1)), 1))) {
        rc->buf[rc->pos++] = (u8)(rc->low >> 24);
        rc->range <<= 8;
        rc->low <<= 8;
    }
}

static inline size_t rc_enc_end(RCEnc *rc) {
    for (int i = 0; i < 4; i++) {
        rc->buf[rc->pos++] = (u8)(rc->low >> 24);
        rc->low <<= 8;
    }
    return rc->pos;
}

typedef struct { const u8 *buf; size_t len, pos; u32 low, range, code; } RCDec;

static inline u8 rc_get(RCDec *rc) { return (rc->pos < rc->len) ? rc->buf[rc->pos++] : 0; }

static inline void rc_dec_start(RCDec *rc, const u8 *buf, size_t len) {
    rc->buf = buf; rc->len = len; rc->pos = 0;
    rc->low = 0; rc->range = 0xFFFFFFFFu; rc->code = 0;
    for (int i = 0; i < 4; i++) rc->code = (rc->code << 8) | rc_get(rc);
}

/* Hoisted pre-decode: computes v = (code - low) / (range >> PREC) before NN runs! */
static inline u16 rc_dec_pre(RCDec *rc) {
    rc->range >>= PREC;
    return (u16)((rc->code - rc->low) / rc->range);
}

/* Branchless NEON finish decode using q0=cum[1..8], q1=cum[9..16] (with q1[7]=TFREQ) */
static inline int rc_dec_post_neon(RCDec *rc, u16 v, uint16x8_t q0, uint16x8_t q1,
                                   const u16 cum[17], u32 *out_freq) {
    uint16x8_t vv = vdupq_n_u16(v);
    int16x8_t m0 = vreinterpretq_s16_u16(vcgeq_u16(vv, q0));
    int16x8_t m1 = vreinterpretq_s16_u16(vcgeq_u16(vv, q1));
    int sym = -(int)vaddvq_s16(vaddq_s16(m0, m1));
    u32 c = cum[sym], f = cum[sym + 1] - c;
    *out_freq = f;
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

static inline int rc_dec_post_uniform(RCDec *rc, u16 v) {
    int sym = (int)(v >> 8);
    if (sym > 15) sym = 15;
    rc->low += rc->range * ((u32)sym << 8);
    rc->range <<= 8;
    while ((rc->low ^ (rc->low + rc->range)) < RC_TOP ||
           (rc->range < RC_BOT && ((rc->range = (u32)(-(int32_t)rc->low) & (RC_BOT - 1)), 1))) {
        rc->code = (rc->code << 8) | rc_get(rc);
        rc->range <<= 8;
        rc->low <<= 8;
    }
    return sym;
}

/* ==================== Zero-Loop FP16 NEON Softmax ==================== */
static __fp16 ONE_HOT_F16[16][16] __attribute__((aligned(64)));
static void init_one_hot(void) {
    memset(ONE_HOT_F16, 0, sizeof(ONE_HOT_F16));
    for (int i = 0; i < 16; i++) ONE_HOT_F16[i][i] = (__fp16)1.0f;
}

static inline void neon_softmax_quantize(float16x8_t lg0, float16x8_t lg1,
                                         float16x8_t p_f16[2],
                                         uint16x8_t *out_q0, uint16x8_t *out_q1,
                                         u16 cum[17]) {
    __fp16 mx = vmaxvq_f16(vmaxq_f16(lg0, lg1));
    float16x8_t vmx = vdupq_n_f16(mx);
    float16x8_t e0 = vexpq_f16_fast(vsubq_f16(lg0, vmx));
    float16x8_t e1 = vexpq_f16_fast(vsubq_f16(lg1, vmx));

    float16x8_t es = vaddq_f16(e0, e1);
    float16x4_t s4 = vadd_f16(vget_low_f16(es), vget_high_f16(es));
    float16x4_t s2 = vpadd_f16(s4, s4);
    float16x4_t s1 = vpadd_f16(s2, s2);
    float16x4_t r1 = vrecpe_f16(s1);
    r1 = vmul_f16(r1, vrecps_f16(s1, r1));
    __fp16 hinv = vget_lane_f16(r1, 0);

    p_f16[0] = vmulq_n_f16(e0, hinv);
    p_f16[1] = vmulq_n_f16(e1, hinv);

    __fp16 hscale = hinv * (__fp16)(TFREQ - 64);
    uint16x8_t one = vdupq_n_u16(1);
    uint16x8_t q0 = vaddq_u16(one, vcvtq_u16_f16(vmulq_n_f16(e0, hscale)));
    uint16x8_t q1 = vaddq_u16(one, vcvtq_u16_f16(vmulq_n_f16(e1, hscale)));

    const uint16x8_t z = vdupq_n_u16(0);
    q0 = vaddq_u16(q0, vextq_u16(z, q0, 7));
    q0 = vaddq_u16(q0, vextq_u16(z, q0, 6));
    q0 = vaddq_u16(q0, vextq_u16(z, q0, 4));

    q1 = vaddq_u16(q1, vextq_u16(z, q1, 7));
    q1 = vaddq_u16(q1, vextq_u16(z, q1, 6));
    q1 = vaddq_u16(q1, vextq_u16(z, q1, 4));
    q1 = vaddq_u16(q1, vdupq_laneq_u16(q0, 7));
    q1 = vsetq_lane_u16(TFREQ, q1, 7);

    vst1q_u16(cum + 0, vextq_u16(z, q0, 7));
    vst1q_u16(cum + 8, vextq_u16(q0, q1, 7));
    cum[16] = TFREQ;
    *out_q0 = q0;
    *out_q1 = q1;
}

/* ==================== L1/L2-Cache-Resident INT8 Fast-Weight State ==================== */
/*
 * 4 compact INT8 fast-weight neural layers (16 bytes/row = 1x int8x16_t):
 *   k=0: O1  (HI=256,  LO=4096 exact) -> 68 KB
 *   k=1: O2  (HI=2048, LO=2048)       -> 64 KB
 *   k=2: O4  (HI=2048, LO=2048)       -> 64 KB
 *   k=3: O7  (HI=2048, LO=2048)       -> 64 KB
 * Total tables = 260 KB/thread (<= 320 KB, 5.8x smaller than 1.52 MB!).
 * Q3.5 fixed-point logits: val / 32.0 in [-4.0, +4.0], gate w_q in Q4 (w * 16).
 */
#define N_FW      4
#define N_HEADS   5   /* 0 = pretrained backbone, 1..4 = INT8 fast-weight layers */

#define HI0_SZ 256u
#define LO0_SZ 4096u
#define HI1_SZ 2048u
#define LO1_SZ 2048u
#define HI2_SZ 2048u
#define LO2_SZ 2048u
#define HI3_SZ 2048u
#define LO3_SZ 2048u

#define TOTAL_ROWS (HI0_SZ + LO0_SZ + HI1_SZ + LO1_SZ + HI2_SZ + LO2_SZ + HI3_SZ + LO3_SZ)
#define TOTAL_TAB_BYTES (TOTAL_ROWS * 16u)

#define LR_GATE     0.014f
#define WD_GATE     0.001f
#define L1_GATE     0.003f
#define SKIP_THRESH 3920u
#define BB_WARMUP_4 64u   /* 64 steps x 4 streams = 256 bytes warm-up per block */

typedef struct {
    int8_t  tabs[TOTAL_TAB_BYTES] __attribute__((aligned(64)));
    int8_t *hi_tab[N_FW];
    int8_t *lo_tab[N_FW];
    float   w_hi[N_HEADS];
    float   w_lo[N_HEADS];
    int8_t  wq_hi[N_FW];
    int8_t  wq_lo[N_FW];
    __fp16  bias_hi[16] __attribute__((aligned(32)));
    __fp16  bias_lo[16] __attribute__((aligned(32)));
} FWState;

static inline float relu_w(float w) { return w > 0.0f ? w : 0.0f; }

static inline int8_t quant_w(float w) {
    if (w <= 0.0f) return 0;
    int v = (int)(w * 16.0f + 0.5f);
    return (int8_t)(v > 64 ? 64 : v);
}

static void fw_init_ptrs(FWState *s) {
    int8_t *p = s->tabs;
    s->hi_tab[0] = p; p += HI0_SZ * 16;
    s->lo_tab[0] = p; p += LO0_SZ * 16;
    s->hi_tab[1] = p; p += HI1_SZ * 16;
    s->lo_tab[1] = p; p += LO1_SZ * 16;
    s->hi_tab[2] = p; p += HI2_SZ * 16;
    s->lo_tab[2] = p; p += LO2_SZ * 16;
    s->hi_tab[3] = p; p += HI3_SZ * 16;
    s->lo_tab[3] = p;
}

static void fw_reset(FWState *s) {
    memset(s->tabs, 0, TOTAL_TAB_BYTES);
    memset(s->bias_hi, 0, sizeof(s->bias_hi));
    memset(s->bias_lo, 0, sizeof(s->bias_lo));
    s->w_hi[0] = 0.35f; s->w_lo[0] = 0.35f;
    for (int k = 1; k < N_HEADS; k++) {
        s->w_hi[k] = 0.15f;
        s->w_lo[k] = 0.15f;
        s->wq_hi[k - 1] = quant_w(s->w_hi[k]);
        s->wq_lo[k - 1] = quant_w(s->w_lo[k]);
    }
}

static inline u32 hash32(u32 x) { x *= 0x9e3779b1u; x ^= x >> 16; return x; }
static inline u32 hash64(u64 x) { x *= 0xff51afd7ed558ccdULL; x ^= x >> 32; return (u32)x; }

static inline float dot_f16(float16x8_t g0, float16x8_t g1, float16x8_t l0, float16x8_t l1) {
    float16x8_t prod = vfmaq_f16(vmulq_f16(g0, l0), g1, l1);
    float16x4_t s4 = vadd_f16(vget_low_f16(prod), vget_high_f16(prod));
    float16x4_t s2 = vpadd_f16(s4, s4);
    float16x4_t s1 = vpadd_f16(s2, s2);
    return (float)vget_lane_f16(s1, 0);
}

static inline float dot_f16_s8(float16x8_t g0, float16x8_t g1, int8x16_t r) {
    float16x8_t l0 = vcvtq_n_f16_s16(vmovl_s8(vget_low_s8(r)), 5);
    float16x8_t l1 = vcvtq_n_f16_s16(vmovl_high_s8(r), 5);
    return dot_f16(g0, g1, l0, l1);
}

/* Mix 4 INT8 rows (Q3.5) with 4 INT8 gate weights (Q4.4) -> FP16 logits */
static inline void mix4_int8_to_f16(int8x16_t r0, int8x16_t r1, int8x16_t r2, int8x16_t r3,
                                    const int8_t wq[4],
                                    float16x8_t bias0, float16x8_t bias1,
                                    float16x8_t *out0, float16x8_t *out1) {
    int8x8_t w0 = vdup_n_s8(wq[0]);
    int8x8_t w1 = vdup_n_s8(wq[1]);
    int8x8_t w2 = vdup_n_s8(wq[2]);
    int8x8_t w3 = vdup_n_s8(wq[3]);

    int16x8_t a0 = vmull_s8(vget_low_s8(r0), w0);
    int16x8_t a1 = vmull_high_s8(r0, vcombine_s8(w0, w0));
    a0 = vmlal_s8(a0, vget_low_s8(r1), w1);
    a1 = vmlal_high_s8(a1, r1, vcombine_s8(w1, w1));
    a0 = vmlal_s8(a0, vget_low_s8(r2), w2);
    a1 = vmlal_high_s8(a1, r2, vcombine_s8(w2, w2));
    a0 = vmlal_s8(a0, vget_low_s8(r3), w3);
    a1 = vmlal_high_s8(a1, r3, vcombine_s8(w3, w3));

    /* Q3.5 * Q4.4 = Q7.9 -> convert with right shift 9 */
    *out0 = vaddq_f16(bias0, vcvtq_n_f16_s16(a0, 9));
    *out1 = vaddq_f16(bias1, vcvtq_n_f16_s16(a1, 9));
}

/* Fast INT8 SGD update for 4 rows using 1 FP16->INT8 gradient conversion */
static inline void update4_int8(int8_t *p0, int8_t *p1, int8_t *p2, int8_t *p3,
                                int8x16_t r0, int8x16_t r1, int8x16_t r2, int8x16_t r3,
                                float16x8_t g0, float16x8_t g1) {
    /* Base step: lr=0.90 in Q3.5 -> 28.8 */
    int16x8_t d0 = vcvtnq_s16_f16(vmulq_n_f16(g0, (__fp16)28.0f));
    int16x8_t d1 = vcvtnq_s16_f16(vmulq_n_f16(g1, (__fp16)28.0f));
    int8x16_t db = vcombine_s8(vqmovn_s16(d0), vqmovn_s16(d1));
    int8x16_t dh = vshrq_n_s8(db, 1);         /* ~0.5x */
    int8x16_t d15 = vqaddq_s8(db, dh);        /* ~1.5x (lr ~ 1.35) */
    int8x16_t d20 = vqaddq_s8(db, db);        /* ~2.0x (lr ~ 1.75) */

    vst1q_s8(p0, vqsubq_s8(r0, db));
    vst1q_s8(p1, vqsubq_s8(r1, d15));
    vst1q_s8(p2, vqsubq_s8(r2, d20));
    vst1q_s8(p3, vqsubq_s8(r3, d20));
}

static inline void compute_ctx4(u64 h8, u32 idx[4]) {
    idx[0] = (u32)(h8 & 0xFFu);
    idx[1] = hash32((u32)(h8 & 0xFFFFu));
    idx[2] = hash32((u32)(h8 & 0xFFFFFFFFu));
    idx[3] = hash64(h8 & 0x00FFFFFFFFFFFFFFULL);
}

/* ==================== 4-Way Interleaved Block Compress ==================== */
static size_t compress_block_4way(const Model *bb, FWState *fw,
                                  const u8 *data, size_t n,
                                  u8 *scratch, u8 **out_buf) {
    fw_reset(fw);
    size_t len4 = n / 4;
    size_t tail = n - len4 * 4;
    const u8 *src[4] = { data, data + len4, data + 2 * len4, data + 3 * len4 };
    size_t sub_cap = len4 + 2048;
    RCEnc rc[4];
    for (int s = 0; s < 4; s++) rc_enc_start(&rc[s], scratch + s * sub_cap);

    u64 h8[4] = { 0, 0, 0, 0 };
    const float16x8_t v_unif = vdupq_n_f16((__fp16)0.0625f);

    for (size_t t = 0; t < len4; t++) {
        int run_bb = (t < BB_WARMUP_4);
        int upd_gate = (t < 32) || ((t & 7) == 0);
        int hi[4], lo[4];
        u32 idx[4][4];

        #pragma unroll
        for (int s = 0; s < 4; s++) {
            u8 b = src[s][t];
            hi[s] = b >> 4;
            lo[s] = b & 15;
            compute_ctx4(h8[s], idx[s]);
        }

        /* ---- HIGH NIBBLE (4-way lockstep) ---- */
        int sum_wq_hi = (int)fw->wq_hi[0] + fw->wq_hi[1] + fw->wq_hi[2] + fw->wq_hi[3];
        float w0_hi = run_bb ? relu_w(fw->w_hi[0]) : 0.0f;
        float16x8_t bb_h[4][4];

        if (__builtin_expect(sum_wq_hi == 0 && w0_hi == 0.0f && !upd_gate, 0)) {
            #pragma unroll
            for (int s = 0; s < 4; s++) rc_encode(&rc[s], (u32)hi[s] << 8, 256u);
        } else {
            int8_t *rp[4][4];
            int8x16_t rv[4][4];
            float16x8_t mix0[4], mix1[4];
            float16x8_t bb_lg[4][2];
            float16x8_t b0 = vld1q_f16(fw->bias_hi + 0);
            float16x8_t b1 = vld1q_f16(fw->bias_hi + 8);

            #pragma unroll
            for (int s = 0; s < 4; s++) {
                rp[s][0] = fw->hi_tab[0] + (idx[s][0] & (HI0_SZ - 1)) * 16;
                rp[s][1] = fw->hi_tab[1] + (idx[s][1] & (HI1_SZ - 1)) * 16;
                rp[s][2] = fw->hi_tab[2] + (idx[s][2] & (HI2_SZ - 1)) * 16;
                rp[s][3] = fw->hi_tab[3] + (idx[s][3] & (HI3_SZ - 1)) * 16;
                rv[s][0] = vld1q_s8(rp[s][0]);
                rv[s][1] = vld1q_s8(rp[s][1]);
                rv[s][2] = vld1q_s8(rp[s][2]);
                rv[s][3] = vld1q_s8(rp[s][3]);
                mix4_int8_to_f16(rv[s][0], rv[s][1], rv[s][2], rv[s][3],
                                 fw->wq_hi, b0, b1, &mix0[s], &mix1[s]);
                if (__builtin_expect(run_bb, 0)) {
                    backbone_forward_hi(bb, (int)(h8[s] & 0xFF), (int)((h8[s] >> 8) & 0xFF),
                                        (int)((h8[s] >> 16) & 0xFF), (int)((h8[s] >> 24) & 0xFF),
                                        bb_h[s], bb_lg[s]);
                    mix0[s] = vfmaq_n_f16(mix0[s], bb_lg[s][0], (__fp16)w0_hi);
                    mix1[s] = vfmaq_n_f16(mix1[s], bb_lg[s][1], (__fp16)w0_hi);
                }
            }

            float16x8_t p_f16[4][2];
            u32 freq_hi[4];
            if (__builtin_expect(sum_wq_hi == 0 && w0_hi == 0.0f, 0)) {
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    p_f16[s][0] = v_unif; p_f16[s][1] = v_unif; freq_hi[s] = 256u;
                    rc_encode(&rc[s], (u32)hi[s] << 8, 256u);
                }
            } else {
                u16 cum[4][17];
                uint16x8_t q0[4], q1[4];
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    neon_softmax_quantize(mix0[s], mix1[s], p_f16[s], &q0[s], &q1[s], cum[s]);
                }
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    freq_hi[s] = cum[s][hi[s] + 1] - cum[s][hi[s]];
                    rc_encode(&rc[s], cum[s][hi[s]], freq_hi[s]);
                }
            }

            for (int s = 0; s < 4; s++) {
                if (freq_hi[s] <= SKIP_THRESH || (upd_gate && s == 0)) {
                    float16x8_t g0 = vsubq_f16(p_f16[s][0], vld1q_f16(ONE_HOT_F16[hi[s]] + 0));
                    float16x8_t g1 = vsubq_f16(p_f16[s][1], vld1q_f16(ONE_HOT_F16[hi[s]] + 8));
                    if (upd_gate && s == 0) {
                        float lrg = (t < 32) ? LR_GATE * 2.0f : LR_GATE * 3.0f;
                        if (run_bb) {
                            float d = dot_f16(g0, g1, bb_lg[0][0], bb_lg[0][1]);
                            float nw = fw->w_hi[0] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                            if (nw < -0.30f) nw = -0.30f; else if (nw > 4.0f) nw = 4.0f;
                            fw->w_hi[0] = nw;
                        }
                        for (int k = 0; k < N_FW; k++) {
                            float d = dot_f16_s8(g0, g1, rv[0][k]);
                            float nw = fw->w_hi[k + 1] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                            if (nw < -0.30f) nw = -0.30f; else if (nw > 4.0f) nw = 4.0f;
                            fw->w_hi[k + 1] = nw;
                            fw->wq_hi[k] = quant_w(nw);
                        }
                        if (sum_wq_hi > 0 || w0_hi > 0.0f) {
                            b0 = vfmsq_n_f16(vmulq_n_f16(b0, (__fp16)0.995f), g0, (__fp16)0.02f);
                            b1 = vfmsq_n_f16(vmulq_n_f16(b1, (__fp16)0.995f), g1, (__fp16)0.02f);
                            vst1q_f16(fw->bias_hi + 0, b0);
                            vst1q_f16(fw->bias_hi + 8, b1);
                        }
                    }
                    if (freq_hi[s] <= SKIP_THRESH) {
                        update4_int8(rp[s][0], rp[s][1], rp[s][2], rp[s][3],
                                     rv[s][0], rv[s][1], rv[s][2], rv[s][3], g0, g1);
                    }
                }
            }
        }

        /* ---- LOW NIBBLE (4-way lockstep) ---- */
        int sum_wq_lo = (int)fw->wq_lo[0] + fw->wq_lo[1] + fw->wq_lo[2] + fw->wq_lo[3];
        float w0_lo = run_bb ? relu_w(fw->w_lo[0]) : 0.0f;

        if (__builtin_expect(sum_wq_lo == 0 && w0_lo == 0.0f && !upd_gate, 0)) {
            #pragma unroll
            for (int s = 0; s < 4; s++) rc_encode(&rc[s], (u32)lo[s] << 8, 256u);
        } else {
            int8_t *rp[4][4];
            int8x16_t rv[4][4];
            float16x8_t mix0[4], mix1[4];
            float16x8_t bb_lg[4][2];
            float16x8_t b0 = vld1q_f16(fw->bias_lo + 0);
            float16x8_t b1 = vld1q_f16(fw->bias_lo + 8);

            #pragma unroll
            for (int s = 0; s < 4; s++) {
                u32 hm = (u32)hi[s] * 0x9e3779b9u;
                rp[s][0] = fw->lo_tab[0] + (((idx[s][0] << 4) | (u32)hi[s]) & (LO0_SZ - 1)) * 16;
                rp[s][1] = fw->lo_tab[1] + ((idx[s][1] ^ hm) & (LO1_SZ - 1)) * 16;
                rp[s][2] = fw->lo_tab[2] + ((idx[s][2] ^ hm) & (LO2_SZ - 1)) * 16;
                rp[s][3] = fw->lo_tab[3] + ((idx[s][3] ^ hm) & (LO3_SZ - 1)) * 16;
                rv[s][0] = vld1q_s8(rp[s][0]);
                rv[s][1] = vld1q_s8(rp[s][1]);
                rv[s][2] = vld1q_s8(rp[s][2]);
                rv[s][3] = vld1q_s8(rp[s][3]);
                mix4_int8_to_f16(rv[s][0], rv[s][1], rv[s][2], rv[s][3],
                                 fw->wq_lo, b0, b1, &mix0[s], &mix1[s]);
                if (__builtin_expect(run_bb, 0)) {
                    backbone_forward_lo(bb, bb_h[s], hi[s], bb_lg[s]);
                    mix0[s] = vfmaq_n_f16(mix0[s], bb_lg[s][0], (__fp16)w0_lo);
                    mix1[s] = vfmaq_n_f16(mix1[s], bb_lg[s][1], (__fp16)w0_lo);
                }
            }

            float16x8_t p_f16[4][2];
            u32 freq_lo[4];
            if (__builtin_expect(sum_wq_lo == 0 && w0_lo == 0.0f, 0)) {
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    p_f16[s][0] = v_unif; p_f16[s][1] = v_unif; freq_lo[s] = 256u;
                    rc_encode(&rc[s], (u32)lo[s] << 8, 256u);
                }
            } else {
                u16 cum[4][17];
                uint16x8_t q0[4], q1[4];
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    neon_softmax_quantize(mix0[s], mix1[s], p_f16[s], &q0[s], &q1[s], cum[s]);
                }
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    freq_lo[s] = cum[s][lo[s] + 1] - cum[s][lo[s]];
                    rc_encode(&rc[s], cum[s][lo[s]], freq_lo[s]);
                }
            }

            for (int s = 0; s < 4; s++) {
                if (freq_lo[s] <= SKIP_THRESH || (upd_gate && s == 0)) {
                    float16x8_t g0 = vsubq_f16(p_f16[s][0], vld1q_f16(ONE_HOT_F16[lo[s]] + 0));
                    float16x8_t g1 = vsubq_f16(p_f16[s][1], vld1q_f16(ONE_HOT_F16[lo[s]] + 8));
                    if (upd_gate && s == 0) {
                        float lrg = (t < 32) ? LR_GATE * 2.0f : LR_GATE * 3.0f;
                        if (run_bb) {
                            float d = dot_f16(g0, g1, bb_lg[0][0], bb_lg[0][1]);
                            float nw = fw->w_lo[0] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                            if (nw < -0.30f) nw = -0.30f; else if (nw > 4.0f) nw = 4.0f;
                            fw->w_lo[0] = nw;
                        }
                        for (int k = 0; k < N_FW; k++) {
                            float d = dot_f16_s8(g0, g1, rv[0][k]);
                            float nw = fw->w_lo[k + 1] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                            if (nw < -0.30f) nw = -0.30f; else if (nw > 4.0f) nw = 4.0f;
                            fw->w_lo[k + 1] = nw;
                            fw->wq_lo[k] = quant_w(nw);
                        }
                        if (sum_wq_lo > 0 || w0_lo > 0.0f) {
                            b0 = vfmsq_n_f16(vmulq_n_f16(b0, (__fp16)0.995f), g0, (__fp16)0.02f);
                            b1 = vfmsq_n_f16(vmulq_n_f16(b1, (__fp16)0.995f), g1, (__fp16)0.02f);
                            vst1q_f16(fw->bias_lo + 0, b0);
                            vst1q_f16(fw->bias_lo + 8, b1);
                        }
                    }
                    if (freq_lo[s] <= SKIP_THRESH) {
                        update4_int8(rp[s][0], rp[s][1], rp[s][2], rp[s][3],
                                     rv[s][0], rv[s][1], rv[s][2], rv[s][3], g0, g1);
                    }
                }
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; s++) {
            h8[s] = (h8[s] << 8) | (u64)src[s][t];
        }
    }

    /* Tail bytes (0..3 bytes) encoded uniformly into stream 0 */
    for (size_t i = 0; i < tail; i++) {
        u8 b = data[len4 * 4 + i];
        rc_encode(&rc[0], (u32)(b >> 4) << 8, 256u);
        rc_encode(&rc[0], (u32)(b & 15) << 8, 256u);
    }

    size_t slen[4];
    size_t total = 16;
    for (int s = 0; s < 4; s++) {
        slen[s] = rc_enc_end(&rc[s]);
        total += slen[s];
    }

    u8 *out = (u8 *)xmalloc(total);
    for (int s = 0; s < 4; s++) wr32(out + s * 4, (u32)slen[s]);
    size_t off = 16;
    for (int s = 0; s < 4; s++) {
        memcpy(out + off, rc[s].buf, slen[s]);
        off += slen[s];
    }
    *out_buf = out;
    return total;
}

/* ==================== 4-Way Interleaved Block Decompress ==================== */
static void decompress_block_4way(const Model *bb, FWState *fw,
                                  const u8 *pay, size_t pay_len,
                                  size_t out_len, u8 *out) {
    (void)pay_len;
    fw_reset(fw);
    size_t len4 = out_len / 4;
    size_t tail = out_len - len4 * 4;
    u8 *dst[4] = { out, out + len4, out + 2 * len4, out + 3 * len4 };

    RCDec rc[4];
    size_t off = 16;
    for (int s = 0; s < 4; s++) {
        u32 slen = rd32(pay + s * 4);
        rc_dec_start(&rc[s], pay + off, slen);
        off += slen;
    }

    u64 h8[4] = { 0, 0, 0, 0 };
    const float16x8_t v_unif = vdupq_n_f16((__fp16)0.0625f);

    for (size_t t = 0; t < len4; t++) {
        int run_bb = (t < BB_WARMUP_4);
        int upd_gate = (t < 32) || ((t & 7) == 0);
        int hi[4], lo[4];
        u32 idx[4][4];

        /* Hoist all 4 udiv BEFORE NN forward pass! */
        u16 v_hi[4];
        #pragma unroll
        for (int s = 0; s < 4; s++) {
            v_hi[s] = rc_dec_pre(&rc[s]);
            compute_ctx4(h8[s], idx[s]);
        }

        /* ---- HIGH NIBBLE (4-way lockstep) ---- */
        int sum_wq_hi = (int)fw->wq_hi[0] + fw->wq_hi[1] + fw->wq_hi[2] + fw->wq_hi[3];
        float w0_hi = run_bb ? relu_w(fw->w_hi[0]) : 0.0f;
        float16x8_t bb_h[4][4];

        if (__builtin_expect(sum_wq_hi == 0 && w0_hi == 0.0f && !upd_gate, 0)) {
            #pragma unroll
            for (int s = 0; s < 4; s++) hi[s] = rc_dec_post_uniform(&rc[s], v_hi[s]);
        } else {
            int8_t *rp[4][4];
            int8x16_t rv[4][4];
            float16x8_t mix0[4], mix1[4];
            float16x8_t bb_lg[4][2];
            float16x8_t b0 = vld1q_f16(fw->bias_hi + 0);
            float16x8_t b1 = vld1q_f16(fw->bias_hi + 8);

            #pragma unroll
            for (int s = 0; s < 4; s++) {
                rp[s][0] = fw->hi_tab[0] + (idx[s][0] & (HI0_SZ - 1)) * 16;
                rp[s][1] = fw->hi_tab[1] + (idx[s][1] & (HI1_SZ - 1)) * 16;
                rp[s][2] = fw->hi_tab[2] + (idx[s][2] & (HI2_SZ - 1)) * 16;
                rp[s][3] = fw->hi_tab[3] + (idx[s][3] & (HI3_SZ - 1)) * 16;
                rv[s][0] = vld1q_s8(rp[s][0]);
                rv[s][1] = vld1q_s8(rp[s][1]);
                rv[s][2] = vld1q_s8(rp[s][2]);
                rv[s][3] = vld1q_s8(rp[s][3]);
                mix4_int8_to_f16(rv[s][0], rv[s][1], rv[s][2], rv[s][3],
                                 fw->wq_hi, b0, b1, &mix0[s], &mix1[s]);
                if (__builtin_expect(run_bb, 0)) {
                    backbone_forward_hi(bb, (int)(h8[s] & 0xFF), (int)((h8[s] >> 8) & 0xFF),
                                        (int)((h8[s] >> 16) & 0xFF), (int)((h8[s] >> 24) & 0xFF),
                                        bb_h[s], bb_lg[s]);
                    mix0[s] = vfmaq_n_f16(mix0[s], bb_lg[s][0], (__fp16)w0_hi);
                    mix1[s] = vfmaq_n_f16(mix1[s], bb_lg[s][1], (__fp16)w0_hi);
                }
            }

            float16x8_t p_f16[4][2];
            u32 freq_hi[4];
            if (__builtin_expect(sum_wq_hi == 0 && w0_hi == 0.0f, 0)) {
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    p_f16[s][0] = v_unif; p_f16[s][1] = v_unif; freq_hi[s] = 256u;
                    hi[s] = rc_dec_post_uniform(&rc[s], v_hi[s]);
                }
            } else {
                u16 cum[4][17];
                uint16x8_t q0[4], q1[4];
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    neon_softmax_quantize(mix0[s], mix1[s], p_f16[s], &q0[s], &q1[s], cum[s]);
                }
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    hi[s] = rc_dec_post_neon(&rc[s], v_hi[s], q0[s], q1[s], cum[s], &freq_hi[s]);
                }
            }

            for (int s = 0; s < 4; s++) {
                if (freq_hi[s] <= SKIP_THRESH || (upd_gate && s == 0)) {
                    float16x8_t g0 = vsubq_f16(p_f16[s][0], vld1q_f16(ONE_HOT_F16[hi[s]] + 0));
                    float16x8_t g1 = vsubq_f16(p_f16[s][1], vld1q_f16(ONE_HOT_F16[hi[s]] + 8));
                    if (upd_gate && s == 0) {
                        float lrg = (t < 32) ? LR_GATE * 2.0f : LR_GATE * 3.0f;
                        if (run_bb) {
                            float d = dot_f16(g0, g1, bb_lg[0][0], bb_lg[0][1]);
                            float nw = fw->w_hi[0] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                            if (nw < -0.30f) nw = -0.30f; else if (nw > 4.0f) nw = 4.0f;
                            fw->w_hi[0] = nw;
                        }
                        for (int k = 0; k < N_FW; k++) {
                            float d = dot_f16_s8(g0, g1, rv[0][k]);
                            float nw = fw->w_hi[k + 1] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                            if (nw < -0.30f) nw = -0.30f; else if (nw > 4.0f) nw = 4.0f;
                            fw->w_hi[k + 1] = nw;
                            fw->wq_hi[k] = quant_w(nw);
                        }
                        if (sum_wq_hi > 0 || w0_hi > 0.0f) {
                            b0 = vfmsq_n_f16(vmulq_n_f16(b0, (__fp16)0.995f), g0, (__fp16)0.02f);
                            b1 = vfmsq_n_f16(vmulq_n_f16(b1, (__fp16)0.995f), g1, (__fp16)0.02f);
                            vst1q_f16(fw->bias_hi + 0, b0);
                            vst1q_f16(fw->bias_hi + 8, b1);
                        }
                    }
                    if (freq_hi[s] <= SKIP_THRESH) {
                        update4_int8(rp[s][0], rp[s][1], rp[s][2], rp[s][3],
                                     rv[s][0], rv[s][1], rv[s][2], rv[s][3], g0, g1);
                    }
                }
            }
        }

        /* Hoist all 4 udiv for LOW nibble BEFORE NN forward pass! */
        u16 v_lo[4];
        #pragma unroll
        for (int s = 0; s < 4; s++) v_lo[s] = rc_dec_pre(&rc[s]);

        /* ---- LOW NIBBLE (4-way lockstep) ---- */
        int sum_wq_lo = (int)fw->wq_lo[0] + fw->wq_lo[1] + fw->wq_lo[2] + fw->wq_lo[3];
        float w0_lo = run_bb ? relu_w(fw->w_lo[0]) : 0.0f;

        if (__builtin_expect(sum_wq_lo == 0 && w0_lo == 0.0f && !upd_gate, 0)) {
            #pragma unroll
            for (int s = 0; s < 4; s++) lo[s] = rc_dec_post_uniform(&rc[s], v_lo[s]);
        } else {
            int8_t *rp[4][4];
            int8x16_t rv[4][4];
            float16x8_t mix0[4], mix1[4];
            float16x8_t bb_lg[4][2];
            float16x8_t b0 = vld1q_f16(fw->bias_lo + 0);
            float16x8_t b1 = vld1q_f16(fw->bias_lo + 8);

            #pragma unroll
            for (int s = 0; s < 4; s++) {
                u32 hm = (u32)hi[s] * 0x9e3779b9u;
                rp[s][0] = fw->lo_tab[0] + (((idx[s][0] << 4) | (u32)hi[s]) & (LO0_SZ - 1)) * 16;
                rp[s][1] = fw->lo_tab[1] + ((idx[s][1] ^ hm) & (LO1_SZ - 1)) * 16;
                rp[s][2] = fw->lo_tab[2] + ((idx[s][2] ^ hm) & (LO2_SZ - 1)) * 16;
                rp[s][3] = fw->lo_tab[3] + ((idx[s][3] ^ hm) & (LO3_SZ - 1)) * 16;
                rv[s][0] = vld1q_s8(rp[s][0]);
                rv[s][1] = vld1q_s8(rp[s][1]);
                rv[s][2] = vld1q_s8(rp[s][2]);
                rv[s][3] = vld1q_s8(rp[s][3]);
                mix4_int8_to_f16(rv[s][0], rv[s][1], rv[s][2], rv[s][3],
                                 fw->wq_lo, b0, b1, &mix0[s], &mix1[s]);
                if (__builtin_expect(run_bb, 0)) {
                    backbone_forward_lo(bb, bb_h[s], hi[s], bb_lg[s]);
                    mix0[s] = vfmaq_n_f16(mix0[s], bb_lg[s][0], (__fp16)w0_lo);
                    mix1[s] = vfmaq_n_f16(mix1[s], bb_lg[s][1], (__fp16)w0_lo);
                }
            }

            float16x8_t p_f16[4][2];
            u32 freq_lo[4];
            if (__builtin_expect(sum_wq_lo == 0 && w0_lo == 0.0f, 0)) {
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    p_f16[s][0] = v_unif; p_f16[s][1] = v_unif; freq_lo[s] = 256u;
                    lo[s] = rc_dec_post_uniform(&rc[s], v_lo[s]);
                }
            } else {
                u16 cum[4][17];
                uint16x8_t q0[4], q1[4];
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    neon_softmax_quantize(mix0[s], mix1[s], p_f16[s], &q0[s], &q1[s], cum[s]);
                }
                #pragma unroll
                for (int s = 0; s < 4; s++) {
                    lo[s] = rc_dec_post_neon(&rc[s], v_lo[s], q0[s], q1[s], cum[s], &freq_lo[s]);
                }
            }

            for (int s = 0; s < 4; s++) {
                if (freq_lo[s] <= SKIP_THRESH || (upd_gate && s == 0)) {
                    float16x8_t g0 = vsubq_f16(p_f16[s][0], vld1q_f16(ONE_HOT_F16[lo[s]] + 0));
                    float16x8_t g1 = vsubq_f16(p_f16[s][1], vld1q_f16(ONE_HOT_F16[lo[s]] + 8));
                    if (upd_gate && s == 0) {
                        float lrg = (t < 32) ? LR_GATE * 2.0f : LR_GATE * 3.0f;
                        if (run_bb) {
                            float d = dot_f16(g0, g1, bb_lg[0][0], bb_lg[0][1]);
                            float nw = fw->w_lo[0] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                            if (nw < -0.30f) nw = -0.30f; else if (nw > 4.0f) nw = 4.0f;
                            fw->w_lo[0] = nw;
                        }
                        for (int k = 0; k < N_FW; k++) {
                            float d = dot_f16_s8(g0, g1, rv[0][k]);
                            float nw = fw->w_lo[k + 1] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                            if (nw < -0.30f) nw = -0.30f; else if (nw > 4.0f) nw = 4.0f;
                            fw->w_lo[k + 1] = nw;
                            fw->wq_lo[k] = quant_w(nw);
                        }
                        if (sum_wq_lo > 0 || w0_lo > 0.0f) {
                            b0 = vfmsq_n_f16(vmulq_n_f16(b0, (__fp16)0.995f), g0, (__fp16)0.02f);
                            b1 = vfmsq_n_f16(vmulq_n_f16(b1, (__fp16)0.995f), g1, (__fp16)0.02f);
                            vst1q_f16(fw->bias_lo + 0, b0);
                            vst1q_f16(fw->bias_lo + 8, b1);
                        }
                    }
                    if (freq_lo[s] <= SKIP_THRESH) {
                        update4_int8(rp[s][0], rp[s][1], rp[s][2], rp[s][3],
                                     rv[s][0], rv[s][1], rv[s][2], rv[s][3], g0, g1);
                    }
                }
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; s++) {
            u8 b = (u8)((hi[s] << 4) | lo[s]);
            dst[s][t] = b;
            h8[s] = (h8[s] << 8) | (u64)b;
        }
    }

    for (size_t i = 0; i < tail; i++) {
        u16 vh = rc_dec_pre(&rc[0]);
        int hi = rc_dec_post_uniform(&rc[0], vh);
        u16 vl = rc_dec_pre(&rc[0]);
        int lo = rc_dec_post_uniform(&rc[0], vl);
        out[len4 * 4 + i] = (u8)((hi << 4) | lo);
    }
}

/* ==================== Parallel Block Drivers ==================== */
typedef struct {
    const Model *m; const u8 *src; size_t n;
    u8 **blocks; size_t *blens; size_t nb;
    size_t *next_b; pthread_mutex_t *mtx;
} CTask;

static void *cworker(void *a) {
    CTask *t = (CTask *)a;
    FWState *fw = (FWState *)xmalloc64(sizeof(FWState));
    fw_init_ptrs(fw);
    u8 *scratch = (u8 *)xmalloc(BLOCK_SIZE + 16384);
    for (;;) {
        pthread_mutex_lock(t->mtx);
        size_t b = (*t->next_b)++;
        pthread_mutex_unlock(t->mtx);
        if (b >= t->nb) break;
        size_t off = b * BLOCK_SIZE;
        size_t len = (t->n - off > BLOCK_SIZE) ? BLOCK_SIZE : (t->n - off);
        t->blens[b] = compress_block_4way(t->m, fw, t->src + off, len, scratch, &t->blocks[b]);
    }
    free(scratch);
    free(fw);
    return NULL;
}

typedef struct {
    const Model *m; u8 **blocks; const size_t *blens; size_t nb;
    u8 *dst; size_t n;
    size_t *next_b; pthread_mutex_t *mtx;
} DTask;

static void *dworker(void *a) {
    DTask *t = (DTask *)a;
    FWState *fw = (FWState *)xmalloc64(sizeof(FWState));
    fw_init_ptrs(fw);
    for (;;) {
        pthread_mutex_lock(t->mtx);
        size_t b = (*t->next_b)++;
        pthread_mutex_unlock(t->mtx);
        if (b >= t->nb) break;
        size_t off = b * BLOCK_SIZE;
        size_t len = (t->n - off > BLOCK_SIZE) ? BLOCK_SIZE : (t->n - off);
        decompress_block_4way(t->m, fw, t->blocks[b], t->blens[b], len, t->dst + off);
    }
    free(fw);
    return NULL;
}

static int get_nt(size_t nb) {
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    if (nc < 1) nc = 1;
    if ((size_t)nc > nb) nc = (long)nb;
    return (int)nc;
}

static void bench_one(const Model *m, const char *path, const char *name, int verify_only_peak,
                      u64 *sum_in, u64 *sum_out, double *sum_ct, double *sum_dt) {
    size_t n;
    u8 *src = read_file_all(path, &n);
    if (!src) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    size_t nb = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    u8 **blocks = (u8 **)xmalloc(nb * sizeof(u8 *));
    size_t *blens = (size_t *)xmalloc(nb * sizeof(size_t));
    int nt = get_nt(nb);

    /* Compress */
    double t0 = now_sec();
    if (nt <= 1) {
        FWState *fw = (FWState *)xmalloc64(sizeof(FWState));
        fw_init_ptrs(fw);
        u8 *scratch = (u8 *)xmalloc(BLOCK_SIZE + 16384);
        for (size_t b = 0; b < nb; b++) {
            size_t off = b * BLOCK_SIZE;
            size_t len = (n - off > BLOCK_SIZE) ? BLOCK_SIZE : (n - off);
            blens[b] = compress_block_4way(m, fw, src + off, len, scratch, &blocks[b]);
        }
        free(scratch); free(fw);
    } else {
        pthread_t *tids = (pthread_t *)xmalloc((size_t)nt * sizeof(pthread_t));
        size_t next_b = 0;
        pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
        CTask task = { m, src, n, blocks, blens, nb, &next_b, &mtx };
        for (int i = 0; i < nt; i++) pthread_create(&tids[i], NULL, cworker, &task);
        for (int i = 0; i < nt; i++) pthread_join(tids[i], NULL);
        free(tids);
    }
    double ct = now_sec() - t0;

    size_t comp_bytes = 32 + nb * 8; /* container header + block table overhead */
    for (size_t b = 0; b < nb; b++) comp_bytes += blens[b];

    if (verify_only_peak) {
        /* PeakMem compress-only mode: report and exit before allocating dst */
        printf("%-16s %10zu -> %10zu (%6.2f%%)  enc: %6.1f MB/s  (nt=%d, FWState=%zu KB)\n",
               name, n, comp_bytes, 100.0 * (double)comp_bytes / (double)n,
               (double)n / 1e6 / ct, nt, sizeof(FWState) / 1024);
        for (size_t b = 0; b < nb; b++) free(blocks[b]);
        free(blocks); free(blens); free(src);
        return;
    }

    /* Decompress */
    u8 *dst = (u8 *)xmalloc(n);
    double t1 = now_sec();
    if (nt <= 1) {
        FWState *fw = (FWState *)xmalloc64(sizeof(FWState));
        fw_init_ptrs(fw);
        for (size_t b = 0; b < nb; b++) {
            size_t off = b * BLOCK_SIZE;
            size_t len = (n - off > BLOCK_SIZE) ? BLOCK_SIZE : (n - off);
            decompress_block_4way(m, fw, blocks[b], blens[b], len, dst + off);
        }
        free(fw);
    } else {
        pthread_t *tids = (pthread_t *)xmalloc((size_t)nt * sizeof(pthread_t));
        size_t next_b = 0;
        pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
        DTask task = { m, blocks, blens, nb, dst, n, &next_b, &mtx };
        for (int i = 0; i < nt; i++) pthread_create(&tids[i], NULL, dworker, &task);
        for (int i = 0; i < nt; i++) pthread_join(tids[i], NULL);
        free(tids);
    }
    double dt = now_sec() - t1;

    int ok = (memcmp(src, dst, n) == 0);
    if (!ok) {
        for (size_t i = 0; i < n; i++) {
            if (src[i] != dst[i]) {
                size_t blk = i / BLOCK_SIZE;
                size_t boff = i % BLOCK_SIZE;
                fprintf(stderr, "  MISMATCH at byte %zu (blk=%zu, boff=%zu, blen=%zu): src=%02x dst=%02x\n",
                        i, blk, boff, blens[blk], src[i], dst[i]);
                break;
            }
        }
    }
    printf("%-16s %10zu -> %10zu (%6.2f%%)  enc: %6.1f MB/s  dec: %6.1f MB/s  %s\n",
           name, n, comp_bytes, 100.0 * (double)comp_bytes / (double)n,
           (double)n / 1e6 / ct, (double)n / 1e6 / dt, ok ? "EXACT" : "MISMATCH!");
    if (!ok) exit(3);

    if (sum_in) *sum_in += n;
    if (sum_out) *sum_out += comp_bytes;
    if (sum_ct) *sum_ct += ct;
    if (sum_dt) *sum_dt += dt;

    for (size_t b = 0; b < nb; b++) free(blocks[b]);
    free(blocks); free(blens); free(dst); free(src);
}

int main(int argc, char **argv) {
    init_one_hot();
    const char *model_path = "/Users/wsb/lp-gz/models/neon_slm.bin";
    Model *m = model_load(model_path);

    if (argc >= 3 && !strcmp(argv[1], "--peak")) {
        bench_one(m, argv[2], argv[2], 1, NULL, NULL, NULL, NULL);
        free(m);
        return 0;
    }

    printf("NeonFW-SLM 4-Way INT8 Prototype | FWState: %zu bytes (%.1f KB/thread) | BLOCK=%u\n",
           sizeof(FWState), (double)sizeof(FWState) / 1024.0, BLOCK_SIZE);
    printf("------------------------------------------------------------------------------------\n");

    const char *files[7] = {
        "code.src", "docs.md", "telemetry.json", "arm64.bin",
        "image.ppm", "random.bin", "large_mixed.bin"
    };
    u64 sum_in = 0, sum_out = 0;
    double sum_ct = 0, sum_dt = 0;
    for (int i = 0; i < 7; i++) {
        char path[512];
        snprintf(path, sizeof path, "/Users/wsb/lp-gz/bench/corpus/%s", files[i]);
        bench_one(m, path, files[i], 0, &sum_in, &sum_out, &sum_ct, &sum_dt);
    }
    printf("------------------------------------------------------------------------------------\n");
    printf("%-16s %10llu -> %10llu (%6.2f%%)  enc: %6.1f MB/s  dec: %6.1f MB/s  ALL EXACT\n",
           "CORE CORPUS AGG", (unsigned long long)sum_in, (unsigned long long)sum_out,
           100.0 * (double)sum_out / (double)sum_in,
           (double)sum_in / 1e6 / sum_ct, (double)sum_in / 1e6 / sum_dt);
    free(m);
    return 0;
}
