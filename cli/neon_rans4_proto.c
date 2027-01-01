/*
 * neon_rans4_proto.c — 4-Stream Lockstep Chunked Online-SGD + Branchless
 * Division-Free 4-Way Interleaved rANS NeonFW-SLM prototype.
 *
 * 100% AI-ONLY neural compression:
 *   - Pretrained NeonBackbone (NSLM0001, 90 KB, fused FP16 NEON tables)
 *     active on cold-start warm-up (t < 256 per stream).
 *   - 5 Compact Cache-Resident Online-SGD Fast-Weight Neural Layers (O1, O2, O4, O7, S3)
 *     stored in int8 Q3.4 fixed-point (16 B/row = 1x int8x16_t, 308 KB/thread).
 *   - Integer NEON vmlal_s8 / vmlal_high_s8 logit mixing + vcvtq_n_f16_s16(acc, 8).
 *   - Online-SGD ReLU-deadzone Neural Gate / Logit Mixer with L1 regularization.
 *   - 4-Way Branchless Division-Free rANS (4 independent u16 bitstreams, PREC=12).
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

#define BLOCK_SIZE   131072u
#define SC_STEPS     4096u    /* 4096 steps * 4 streams = 16384 B per rANS super-chunk */
#define PREC         12
#define TFREQ        (1u << PREC)
#define RANS_L       (1u << 16)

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
    if (!p) { fprintf(stderr, "neon_rans4_proto: OOM\n"); exit(2); }
    return p;
}

static void *xmalloc64(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n ? n : 64) != 0 || !p) {
        fprintf(stderr, "neon_rans4_proto: OOM\n");
        exit(2);
    }
    return p;
}

static void die(const char *m) { fprintf(stderr, "neon_rans4_proto: %s\n", m); exit(1); }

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
    float16x8_t nx = vmaxq_f16(vminq_f16(vnegq_f16(x), vdupq_n_f16((__fp16)10.0f)),
                               vdupq_n_f16((__fp16)-10.0f));
    int16x8_t i = vaddq_s16(vcvtq_s16_f16(vmulq_n_f16(nx, (__fp16)1477.3f)), vdupq_n_s16(15316));
    float16x8_t ex  = vreinterpretq_f16_s16(i);
    float16x8_t den = vaddq_f16(vdupq_n_f16((__fp16)1.0f), ex);
    float16x8_t inv = vrecpeq_f16(den);
    inv = vmulq_f16(inv, vrecpsq_f16(den, inv));
    return vmulq_f16(x, inv);
}

/* ==================== Pretrained NeonBackbone (Fused FP16) ==================== */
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
    if (!buf) die("cannot open model file");
    if (n < 20 || memcmp(buf, "NSLM0001", 8) != 0) die("not an NSLM0001 model");
    u32 d_emb = rd32(buf + 8), d_hid = rd32(buf + 12), n_t = rd32(buf + 16);
    if (d_emb != 16 || d_hid != 32 || n_t != 12) die("unsupported NSLM0001 dims");
    const float *slots[12];
    size_t off = 20;
    for (int i = 0; i < 12; i++) {
        if (off + 4 > n) die("model truncated");
        u32 nf = rd32(buf + off); off += 4;
        if (off + (size_t)nf * 4 > n) die("model truncated");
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

/* ==================== Division-Free Branchless rANS ==================== */
static u64 RANS_RCP64[TFREQ + 1];
static __fp16 ONE_HOT_F16[16][16] __attribute__((aligned(64)));

static void init_tables(void) {
    RANS_RCP64[0] = 0;
    RANS_RCP64[1] = 0;
    for (u32 d = 2; d <= TFREQ; d++) {
        __uint128_t num = ((__uint128_t)1 << 64) + (d - 1);
        RANS_RCP64[d] = (u64)(num / d);
    }
    memset(ONE_HOT_F16, 0, sizeof(ONE_HOT_F16));
    for (int i = 0; i < 16; i++) ONE_HOT_F16[i][i] = (__fp16)1.0f;
}

static inline u32 rans_enc_sym(u32 x, u32 cum, u32 freq, u16 **ptr) {
    u32 need = (x >= (freq << 20));
    (*ptr)[-1] = (u16)(x & 0xFFFFu);
    *ptr -= need;
    x = need ? (x >> 16) : x;
    u32 q = (freq == 1u) ? x : (u32)(((__uint128_t)x * RANS_RCP64[freq]) >> 64);
    u32 r = x - q * freq;
    return (q << PREC) + r + cum;
}

/* ==================== Zero-Loop FP16 NEON Softmax + Branchless Lookup ==================== */
static inline void neon_softmax_quantize_fast(float16x8_t lg0, float16x8_t lg1,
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

    __fp16 hscale = hinv * (__fp16)(TFREQ - 32);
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

    *out_q0 = q0;
    *out_q1 = q1;
    cum[0] = 0;
    vst1q_u16(cum + 1, q0);
    vst1q_u16(cum + 9, q1);
}

static inline int neon_rans_decode_sym(u32 *x_io, const u16 **ptr_io,
                                       uint16x8_t q0, uint16x8_t q1, const u16 cum[17],
                                       u32 *out_freq) {
    u32 x = *x_io;
    u32 v = x & (TFREQ - 1u);
    uint16x8_t vv = vdupq_n_u16((u16)v);
    int16x8_t m0 = vreinterpretq_s16_u16(vcgeq_u16(vv, q0));
    int16x8_t m1 = vreinterpretq_s16_u16(vcgeq_u16(vv, q1));
    int sym = -(int)vaddvq_s16(vaddq_s16(m0, m1));
    u32 c = cum[sym];
    u32 f = cum[sym + 1] - c;
    x = f * (x >> PREC) + (v - c);
    u32 need = (x < RANS_L);
    const u16 *p = *ptr_io;
    u32 w = (u32)(*p);
    x = need ? ((x << 16) | w) : x;
    *ptr_io = p + need;
    *x_io = x;
    *out_freq = f;
    return sym;
}

/* ==================== Compact Cache-Resident FWState (308 KB) ==================== */
#define N_FW        5
#define N_HEADS     (N_FW + 1)
#define Q_SCALE     16.0f
#define Q_INV_SCALE 0.0625f

/* 5 layers: O1, O2, O4, O7, S3 -> total 19,712 rows * 16 B = 315,392 B (308.0 KB) */
#define HI0_SZ  256u
#define HI1_SZ  1024u
#define HI2_SZ  4096u
#define HI3_SZ  2048u
#define HI4_SZ  512u
#define LO0_SZ  4096u
#define LO1_SZ  1024u
#define LO2_SZ  4096u
#define LO3_SZ  2048u
#define LO4_SZ  512u

#define HI1_MASK (HI1_SZ - 1u)
#define HI2_MASK (HI2_SZ - 1u)
#define HI3_MASK (HI3_SZ - 1u)
#define HI4_MASK (HI4_SZ - 1u)
#define LO1_MASK (LO1_SZ - 1u)
#define LO2_MASK (LO2_SZ - 1u)
#define LO3_MASK (LO3_SZ - 1u)
#define LO4_MASK (LO4_SZ - 1u)

static const float LR_FW[N_FW] = { 0.85f, 1.15f, 1.45f, 1.65f, 1.30f };
#define WD_FW       0.0025f
#define LR_GATE     0.012f
#define WD_GATE     0.001f
#define L1_GATE     0.003f
#define LR_BIAS     0.005f
#define SKIP_THRESH 3920u
#define BB_WARMUP   128u

typedef struct {
    int8_t hi0[HI0_SZ * 16] __attribute__((aligned(64)));
    int8_t hi1[HI1_SZ * 16] __attribute__((aligned(64)));
    int8_t hi2[HI2_SZ * 16] __attribute__((aligned(64)));
    int8_t hi3[HI3_SZ * 16] __attribute__((aligned(64)));
    int8_t hi4[HI4_SZ * 16] __attribute__((aligned(64)));
    int8_t lo0[LO0_SZ * 16] __attribute__((aligned(64)));
    int8_t lo1[LO1_SZ * 16] __attribute__((aligned(64)));
    int8_t lo2[LO2_SZ * 16] __attribute__((aligned(64)));
    int8_t lo3[LO3_SZ * 16] __attribute__((aligned(64)));
    int8_t lo4[LO4_SZ * 16] __attribute__((aligned(64)));
    float  w_hi[N_HEADS];
    float  w_lo[N_HEADS];
    __fp16 bias_hi[16] __attribute__((aligned(32)));
    __fp16 bias_lo[16] __attribute__((aligned(32)));
} FWState;

static void fw_reset(FWState *s) {
    memset(s, 0, sizeof(FWState));
    s->w_hi[0] = 0.35f;
    s->w_lo[0] = 0.35f;
    for (int k = 1; k < N_HEADS; k++) {
        s->w_hi[k] = 0.10f;
        s->w_lo[k] = 0.10f;
    }
}

static inline u32 hash32(u32 x) { x *= 0x9e3779b1u; x ^= x >> 16; return x; }
static inline u32 hash64(u64 x) { x *= 0xff51afd7ed558ccdULL; x ^= x >> 32; return (u32)x; }
static inline float relu_w(float w) { return w > 0.0f ? w : 0.0f; }

static inline int8_t quant_gw(float w) {
    if (w <= 0.0f) return 0;
    int v = (int)(w * 16.0f + 0.5f);
    if (v > 50) v = 50; /* 5 * 127 * 50 = 31750 < 32767: guaranteed no int16 overflow */
    return (int8_t)v;
}

static inline float dot_f16(float16x8_t g0, float16x8_t g1, float16x8_t l0, float16x8_t l1) {
    float16x8_t prod = vfmaq_f16(vmulq_f16(g0, l0), g1, l1);
    float16x4_t s4 = vadd_f16(vget_low_f16(prod), vget_high_f16(prod));
    float16x4_t s2 = vpadd_f16(s4, s4);
    float16x4_t s1 = vpadd_f16(s2, s2);
    return (float)vget_lane_f16(s1, 0);
}

static inline float dot_f16_s8(float16x8_t g0, float16x8_t g1, int8x16_t v) {
    float16x8_t l0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(v)));
    float16x8_t l1 = vcvtq_f16_s16(vmovl_high_s8(v));
    return dot_f16(g0, g1, l0, l1) * Q_INV_SCALE;
}

static inline void update_s8_row(int8_t *row, float16x8_t g0, float16x8_t g1,
                                 __fp16 lr_q, __fp16 decay) {
    int8x16_t v = vld1q_s8(row);
    float16x8_t r0 = vcvtq_f16_s16(vmovl_s8(vget_low_s8(v)));
    float16x8_t r1 = vcvtq_f16_s16(vmovl_high_s8(v));
    r0 = vfmsq_n_f16(vmulq_n_f16(r0, decay), g0, lr_q);
    r1 = vfmsq_n_f16(vmulq_n_f16(r1, decay), g1, lr_q);
    int8x8_t q0 = vqmovn_s16(vcvtnq_s16_f16(r0));
    int8x8_t q1 = vqmovn_s16(vcvtnq_s16_f16(r1));
    vst1q_s8(row, vcombine_s8(q0, q1));
}

static inline void update_bias_row(__fp16 *row, float16x8_t g0, float16x8_t g1,
                                   __fp16 lr, __fp16 decay) {
    float16x8_t r0 = vld1q_f16(row + 0);
    float16x8_t r1 = vld1q_f16(row + 8);
    r0 = vfmsq_n_f16(vmulq_n_f16(r0, decay), g0, lr);
    r1 = vfmsq_n_f16(vmulq_n_f16(r1, decay), g1, lr);
    vst1q_f16(row + 0, r0);
    vst1q_f16(row + 8, r1);
}

static inline void compute_ctx5(u64 h, u32 idx[N_FW]) {
    u32 b1 = (u32)(h & 0xFFu);
    u32 b3 = (u32)((h >> 16) & 0xFFu);
    u32 b6 = (u32)((h >> 40) & 0xFFu);
    u32 d3 = ((b3 - b6) >> 3) & 0x1Fu;
    u32 s3 = (b3 << 5) | d3;
    idx[0] = b1;
    idx[1] = hash32((u32)(h & 0xFFFFu));
    idx[2] = hash32((u32)(h & 0xFFFFFFFFu));
    idx[3] = hash64(h & 0x00FFFFFFFFFFFFFFULL);
    idx[4] = hash32(s3);
}

/* ==================== Block Compress / Decompress ==================== */
/*
 * Block wire format:
 *   [u8 rem (0..3)] [rem raw tail bytes]
 *   For each super-chunk (steps = min(SC_STEPS, L - sc_start)):
 *     [u32 nw0][u32 nw1][u32 nw2][u32 nw3]
 *     [u32 x0][u32 x1][u32 x2][u32 x3]
 *     [u16 stream0[nw0]][u16 stream1[nw1]][u16 stream2[nw2]][u16 stream3[nw3]]
 *   Followed by 8 zero padding bytes at end of block so branchless speculative *r_ptr is always in-bounds.
 */

typedef struct {
    u8    *buf;
    size_t len, cap;
} OutBuf;

static void outbuf_init(OutBuf *b, size_t cap) {
    b->cap = cap > 4096 ? cap : 4096;
    b->buf = (u8 *)xmalloc(b->cap);
    b->len = 0;
}
static void outbuf_reserve(OutBuf *b, size_t extra) {
    if (b->len + extra > b->cap) {
        while (b->len + extra > b->cap) b->cap *= 2;
        b->buf = (u8 *)realloc(b->buf, b->cap);
        if (!b->buf) die("OOM");
    }
}

typedef struct {
    FWState fw;
    u32    *sym_buf[4];      /* 4 * (SC_STEPS * 2) entries: packed (cum<<16)|freq */
    u16    *rans_scratch[4]; /* 4 * (SC_STEPS * 2 + 16) u16 words */
} WorkerState;

static void compress_block(const Model *bb, WorkerState *ws, const u8 *data, size_t n, OutBuf *out) {
    FWState *fw = &ws->fw;
    fw_reset(fw);
    outbuf_init(out, n / 2 + 4096);

    size_t L = n / 4;
    u8 rem = (u8)(n - L * 4);
    outbuf_reserve(out, 1 + rem);
    out->buf[out->len++] = rem;
    for (u8 i = 0; i < rem; i++) out->buf[out->len++] = data[L * 4 + i];
    if (L == 0) return;

    const u8 *src[4] = { data, data + L, data + 2 * L, data + 3 * L };
    u64 h8[4] = { 0, 0, 0, 0 };
    const float16x8_t v_unif = vdupq_n_f16((__fp16)0.0625f);
    const __fp16 decay = (__fp16)(1.0f - WD_FW);
    const __fp16 lr0 = (__fp16)(LR_FW[0] * Q_SCALE);
    const __fp16 lr1 = (__fp16)(LR_FW[1] * Q_SCALE);
    const __fp16 lr2 = (__fp16)(LR_FW[2] * Q_SCALE);
    const __fp16 lr3 = (__fp16)(LR_FW[3] * Q_SCALE);
    const __fp16 lr4 = (__fp16)(LR_FW[4] * Q_SCALE);

    for (size_t sc_start = 0; sc_start < L; sc_start += SC_STEPS) {
        size_t sc_len = (L - sc_start > SC_STEPS) ? SC_STEPS : (L - sc_start);

        for (size_t j = 0; j < sc_len; j++) {
            size_t t = sc_start + j;
            int run_bb = (t < BB_WARMUP);
            int upd_gate = (t < 64) || ((t & 7) == 0);

            u8 b[4];
            int hi[4], lo[4];
            for (int s = 0; s < 4; s++) {
                b[s] = src[s][t];
                hi[s] = b[s] >> 4;
                lo[s] = b[s] & 15;
            }

            u32 ctx[4][N_FW];
            float16x8_t bb_h[4][4];
            float16x8_t bb_lg_hi[4][2];

            /* ---- HIGH NIBBLE (4 streams in parallel) ---- */
            int8_t gwh[N_FW];
            int sum_gwh = 0;
            for (int k = 0; k < N_FW; k++) {
                gwh[k] = quant_gw(fw->w_hi[k + 1]);
                sum_gwh += gwh[k];
            }
            float w0_hi_f = run_bb ? relu_w(fw->w_hi[0]) : 0.0f;
            int active_hi = (sum_gwh > 0) || (w0_hi_f > 0.0f);

            if (__builtin_expect(!active_hi && !upd_gate, 0)) {
                for (int s = 0; s < 4; s++) {
                    ws->sym_buf[s][j * 2 + 0] = (((u32)hi[s] * 256u) << 16) | 256u;
                }
            } else {
                int8x8_t vg0 = vdup_n_s8(gwh[0]), vg1 = vdup_n_s8(gwh[1]), vg2 = vdup_n_s8(gwh[2]),
                         vg3 = vdup_n_s8(gwh[3]), vg4 = vdup_n_s8(gwh[4]);
                int8x16_t vq0 = vdupq_n_s8(gwh[0]), vq1 = vdupq_n_s8(gwh[1]), vq2 = vdupq_n_s8(gwh[2]),
                          vq3 = vdupq_n_s8(gwh[3]), vq4 = vdupq_n_s8(gwh[4]);
                float16x8_t bhi0 = vld1q_f16(fw->bias_hi + 0);
                float16x8_t bhi1 = vld1q_f16(fw->bias_hi + 8);
                __fp16 w0h = (__fp16)w0_hi_f;

                int8x16_t r_hi[4][N_FW];
                u32 slot_hi[4][N_FW];
                float16x8_t m0[4], m1[4];

                for (int s = 0; s < 4; s++) {
                    compute_ctx5(h8[s], ctx[s]);
                    slot_hi[s][0] = ctx[s][0];
                    slot_hi[s][1] = ctx[s][1] & HI1_MASK;
                    slot_hi[s][2] = ctx[s][2] & HI2_MASK;
                    slot_hi[s][3] = ctx[s][3] & HI3_MASK;
                    slot_hi[s][4] = ctx[s][4] & HI4_MASK;

                    int8x16_t v0 = vld1q_s8(fw->hi0 + slot_hi[s][0] * 16);
                    int8x16_t v1 = vld1q_s8(fw->hi1 + slot_hi[s][1] * 16);
                    int8x16_t v2 = vld1q_s8(fw->hi2 + slot_hi[s][2] * 16);
                    int8x16_t v3 = vld1q_s8(fw->hi3 + slot_hi[s][3] * 16);
                    int8x16_t v4 = vld1q_s8(fw->hi4 + slot_hi[s][4] * 16);
                    r_hi[s][0] = v0; r_hi[s][1] = v1; r_hi[s][2] = v2; r_hi[s][3] = v3; r_hi[s][4] = v4;

                    int16x8_t a0 = vmull_s8(vget_low_s8(v0), vg0);
                    int16x8_t a1 = vmull_high_s8(v0, vq0);
                    a0 = vmlal_s8(a0, vget_low_s8(v1), vg1);
                    a1 = vmlal_high_s8(a1, v1, vq1);
                    a0 = vmlal_s8(a0, vget_low_s8(v2), vg2);
                    a1 = vmlal_high_s8(a1, v2, vq2);
                    a0 = vmlal_s8(a0, vget_low_s8(v3), vg3);
                    a1 = vmlal_high_s8(a1, v3, vq3);
                    a0 = vmlal_s8(a0, vget_low_s8(v4), vg4);
                    a1 = vmlal_high_s8(a1, v4, vq4);

                    m0[s] = vaddq_f16(bhi0, vcvtq_n_f16_s16(a0, 8));
                    m1[s] = vaddq_f16(bhi1, vcvtq_n_f16_s16(a1, 8));
                    if (run_bb) {
                        u64 h = h8[s];
                        backbone_forward_hi(bb, (int)(h & 0xFF), (int)((h >> 8) & 0xFF),
                                            (int)((h >> 16) & 0xFF), (int)((h >> 24) & 0xFF),
                                            bb_h[s], bb_lg_hi[s]);
                        m0[s] = vfmaq_n_f16(m0[s], bb_lg_hi[s][0], w0h);
                        m1[s] = vfmaq_n_f16(m1[s], bb_lg_hi[s][1], w0h);
                    }
                }

                float16x8_t pf[4][2];
                u32 freq[4];
                if (__builtin_expect(!active_hi, 0)) {
                    for (int s = 0; s < 4; s++) {
                        pf[s][0] = v_unif; pf[s][1] = v_unif; freq[s] = 256u;
                        ws->sym_buf[s][j * 2 + 0] = (((u32)hi[s] * 256u) << 16) | 256u;
                    }
                } else {
                    u16 cum[4][17];
                    uint16x8_t q0, q1;
                    for (int s = 0; s < 4; s++) {
                        neon_softmax_quantize_fast(m0[s], m1[s], pf[s], &q0, &q1, cum[s]);
                    }
                    for (int s = 0; s < 4; s++) {
                        u32 c = cum[s][hi[s]];
                        freq[s] = cum[s][hi[s] + 1] - c;
                        ws->sym_buf[s][j * 2 + 0] = (c << 16) | freq[s];
                    }
                }

                /* Online-SGD update across the 4 streams */
                float lrg = (t < 64) ? LR_GATE : LR_GATE * 2.0f;
                for (int s = 0; s < 4; s++) {
                    if (freq[s] <= SKIP_THRESH || upd_gate) {
                        float16x8_t g0 = vsubq_f16(pf[s][0], vld1q_f16(ONE_HOT_F16[hi[s]] + 0));
                        float16x8_t g1 = vsubq_f16(pf[s][1], vld1q_f16(ONE_HOT_F16[hi[s]] + 8));
                        if (active_hi)
                            update_bias_row(fw->bias_hi, g0, g1, (__fp16)LR_BIAS, (__fp16)0.995f);
                        if (upd_gate) {
                            if (run_bb) {
                                float d = dot_f16(g0, g1, bb_lg_hi[s][0], bb_lg_hi[s][1]);
                                float nw = fw->w_hi[0] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                                if (nw < -0.30f) nw = -0.30f;
                                if (nw > 3.125f) nw = 3.125f;
                                fw->w_hi[0] = nw;
                            }
                            for (int k = 0; k < N_FW; k++) {
                                float d = dot_f16_s8(g0, g1, r_hi[s][k]);
                                float nw = fw->w_hi[k + 1] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                                if (nw < -0.30f) nw = -0.30f;
                                if (nw > 3.125f) nw = 3.125f;
                                fw->w_hi[k + 1] = nw;
                            }
                        }
                        if (freq[s] <= SKIP_THRESH) {
                            update_s8_row(fw->hi0 + slot_hi[s][0] * 16, g0, g1, lr0, decay);
                            update_s8_row(fw->hi1 + slot_hi[s][1] * 16, g0, g1, lr1, decay);
                            update_s8_row(fw->hi2 + slot_hi[s][2] * 16, g0, g1, lr2, decay);
                            update_s8_row(fw->hi3 + slot_hi[s][3] * 16, g0, g1, lr3, decay);
                            update_s8_row(fw->hi4 + slot_hi[s][4] * 16, g0, g1, lr4, decay);
                        }
                    }
                }
            }

            /* ---- LOW NIBBLE (4 streams in parallel) ---- */
            int8_t gwl[N_FW];
            int sum_gwl = 0;
            for (int k = 0; k < N_FW; k++) {
                gwl[k] = quant_gw(fw->w_lo[k + 1]);
                sum_gwl += gwl[k];
            }
            float w0_lo_f = run_bb ? relu_w(fw->w_lo[0]) : 0.0f;
            int active_lo = (sum_gwl > 0) || (w0_lo_f > 0.0f);

            if (__builtin_expect(!active_lo && !upd_gate, 0)) {
                for (int s = 0; s < 4; s++) {
                    ws->sym_buf[s][j * 2 + 1] = (((u32)lo[s] * 256u) << 16) | 256u;
                }
            } else {
                int8x8_t vg0 = vdup_n_s8(gwl[0]), vg1 = vdup_n_s8(gwl[1]), vg2 = vdup_n_s8(gwl[2]),
                         vg3 = vdup_n_s8(gwl[3]), vg4 = vdup_n_s8(gwl[4]);
                int8x16_t vq0 = vdupq_n_s8(gwl[0]), vq1 = vdupq_n_s8(gwl[1]), vq2 = vdupq_n_s8(gwl[2]),
                          vq3 = vdupq_n_s8(gwl[3]), vq4 = vdupq_n_s8(gwl[4]);
                float16x8_t blo0 = vld1q_f16(fw->bias_lo + 0);
                float16x8_t blo1 = vld1q_f16(fw->bias_lo + 8);
                __fp16 w0l = (__fp16)w0_lo_f;

                int8x16_t r_lo[4][N_FW];
                u32 slot_lo[4][N_FW];
                float16x8_t m0[4], m1[4];
                float16x8_t bb_lg_lo[4][2];

                if (!active_hi && !upd_gate) {
                    for (int s = 0; s < 4; s++) compute_ctx5(h8[s], ctx[s]);
                }

                for (int s = 0; s < 4; s++) {
                    u32 hi_mix = (u32)hi[s] * 0x9e3779b9u;
                    slot_lo[s][0] = (ctx[s][0] << 4) | (u32)hi[s];
                    slot_lo[s][1] = (ctx[s][1] ^ hi_mix) & LO1_MASK;
                    slot_lo[s][2] = (ctx[s][2] ^ hi_mix) & LO2_MASK;
                    slot_lo[s][3] = (ctx[s][3] ^ hi_mix) & LO3_MASK;
                    slot_lo[s][4] = (ctx[s][4] ^ hi_mix) & LO4_MASK;

                    int8x16_t v0 = vld1q_s8(fw->lo0 + slot_lo[s][0] * 16);
                    int8x16_t v1 = vld1q_s8(fw->lo1 + slot_lo[s][1] * 16);
                    int8x16_t v2 = vld1q_s8(fw->lo2 + slot_lo[s][2] * 16);
                    int8x16_t v3 = vld1q_s8(fw->lo3 + slot_lo[s][3] * 16);
                    int8x16_t v4 = vld1q_s8(fw->lo4 + slot_lo[s][4] * 16);
                    r_lo[s][0] = v0; r_lo[s][1] = v1; r_lo[s][2] = v2; r_lo[s][3] = v3; r_lo[s][4] = v4;

                    int16x8_t a0 = vmull_s8(vget_low_s8(v0), vg0);
                    int16x8_t a1 = vmull_high_s8(v0, vq0);
                    a0 = vmlal_s8(a0, vget_low_s8(v1), vg1);
                    a1 = vmlal_high_s8(a1, v1, vq1);
                    a0 = vmlal_s8(a0, vget_low_s8(v2), vg2);
                    a1 = vmlal_high_s8(a1, v2, vq2);
                    a0 = vmlal_s8(a0, vget_low_s8(v3), vg3);
                    a1 = vmlal_high_s8(a1, v3, vq3);
                    a0 = vmlal_s8(a0, vget_low_s8(v4), vg4);
                    a1 = vmlal_high_s8(a1, v4, vq4);

                    m0[s] = vaddq_f16(blo0, vcvtq_n_f16_s16(a0, 8));
                    m1[s] = vaddq_f16(blo1, vcvtq_n_f16_s16(a1, 8));
                    if (run_bb) {
                        backbone_forward_lo(bb, bb_h[s], hi[s], bb_lg_lo[s]);
                        m0[s] = vfmaq_n_f16(m0[s], bb_lg_lo[s][0], w0l);
                        m1[s] = vfmaq_n_f16(m1[s], bb_lg_lo[s][1], w0l);
                    }
                }

                float16x8_t pf[4][2];
                u32 freq[4];
                if (__builtin_expect(!active_lo, 0)) {
                    for (int s = 0; s < 4; s++) {
                        pf[s][0] = v_unif; pf[s][1] = v_unif; freq[s] = 256u;
                        ws->sym_buf[s][j * 2 + 1] = (((u32)lo[s] * 256u) << 16) | 256u;
                    }
                } else {
                    u16 cum[4][17];
                    uint16x8_t q0, q1;
                    for (int s = 0; s < 4; s++) {
                        neon_softmax_quantize_fast(m0[s], m1[s], pf[s], &q0, &q1, cum[s]);
                    }
                    for (int s = 0; s < 4; s++) {
                        u32 c = cum[s][lo[s]];
                        freq[s] = cum[s][lo[s] + 1] - c;
                        ws->sym_buf[s][j * 2 + 1] = (c << 16) | freq[s];
                    }
                }

                float lrg = (t < 64) ? LR_GATE : LR_GATE * 2.0f;
                for (int s = 0; s < 4; s++) {
                    if (freq[s] <= SKIP_THRESH || upd_gate) {
                        float16x8_t g0 = vsubq_f16(pf[s][0], vld1q_f16(ONE_HOT_F16[lo[s]] + 0));
                        float16x8_t g1 = vsubq_f16(pf[s][1], vld1q_f16(ONE_HOT_F16[lo[s]] + 8));
                        if (active_lo)
                            update_bias_row(fw->bias_lo, g0, g1, (__fp16)LR_BIAS, (__fp16)0.995f);
                        if (upd_gate) {
                            if (run_bb) {
                                float d = dot_f16(g0, g1, bb_lg_lo[s][0], bb_lg_lo[s][1]);
                                float nw = fw->w_lo[0] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                                if (nw < -0.30f) nw = -0.30f;
                                if (nw > 3.125f) nw = 3.125f;
                                fw->w_lo[0] = nw;
                            }
                            for (int k = 0; k < N_FW; k++) {
                                float d = dot_f16_s8(g0, g1, r_lo[s][k]);
                                float nw = fw->w_lo[k + 1] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                                if (nw < -0.30f) nw = -0.30f;
                                if (nw > 3.125f) nw = 3.125f;
                                fw->w_lo[k + 1] = nw;
                            }
                        }
                        if (freq[s] <= SKIP_THRESH) {
                            update_s8_row(fw->lo0 + slot_lo[s][0] * 16, g0, g1, lr0, decay);
                            update_s8_row(fw->lo1 + slot_lo[s][1] * 16, g0, g1, lr1, decay);
                            update_s8_row(fw->lo2 + slot_lo[s][2] * 16, g0, g1, lr2, decay);
                            update_s8_row(fw->lo3 + slot_lo[s][3] * 16, g0, g1, lr3, decay);
                            update_s8_row(fw->lo4 + slot_lo[s][4] * 16, g0, g1, lr4, decay);
                        }
                    }
                }
            }

            for (int s = 0; s < 4; s++) h8[s] = (h8[s] << 8) | (u64)b[s];
        }

        /* Reverse branchless rANS encode for each of the 4 independent streams */
        u32 x[4] = { RANS_L, RANS_L, RANS_L, RANS_L };
        u16 *r_ptr[4];
        u32 nw[4];
        size_t tot_words = 0;
        for (int s = 0; s < 4; s++) {
            u16 *end = ws->rans_scratch[s] + (SC_STEPS * 2 + 16);
            u16 *p = end;
            u32 xs = RANS_L;
            const u32 *sb = ws->sym_buf[s];
            for (size_t i = sc_len; i-- > 0; ) {
                u32 slo = sb[i * 2 + 1];
                u32 shi = sb[i * 2 + 0];
                xs = rans_enc_sym(xs, slo >> 16, slo & 0xFFFFu, &p);
                xs = rans_enc_sym(xs, shi >> 16, shi & 0xFFFFu, &p);
            }
            x[s] = xs;
            r_ptr[s] = p;
            nw[s] = (u32)(end - p);
            tot_words += nw[s];
        }

        size_t sc_bytes = 32 + tot_words * 2;
        outbuf_reserve(out, sc_bytes + 8);
        u8 *dst = out->buf + out->len;
        for (int s = 0; s < 4; s++) wr32(dst + s * 4, nw[s]);
        for (int s = 0; s < 4; s++) wr32(dst + 16 + s * 4, x[s]);
        u8 *wp = dst + 32;
        for (int s = 0; s < 4; s++) {
            if (nw[s]) {
                memcpy(wp, r_ptr[s], (size_t)nw[s] * 2);
                wp += (size_t)nw[s] * 2;
            }
        }
        out->len += sc_bytes;
    }

    /* 8 zero bytes padding for safe branchless speculative u16 loads on decode */
    outbuf_reserve(out, 8);
    memset(out->buf + out->len, 0, 8);
    out->len += 8;
}

static void decompress_block(const Model *bb, FWState *fw, const u8 *pay, size_t pay_len,
                             size_t out_len, u8 *out) {
    (void)pay_len;
    fw_reset(fw);

    size_t L = out_len / 4;
    u8 rem = pay[0];
    size_t pos = 1;
    for (u8 i = 0; i < rem; i++) out[L * 4 + i] = pay[pos++];
    if (L == 0) return;

    u8 *dst[4] = { out, out + L, out + 2 * L, out + 3 * L };
    u64 h8[4] = { 0, 0, 0, 0 };
    const float16x8_t v_unif = vdupq_n_f16((__fp16)0.0625f);
    const __fp16 decay = (__fp16)(1.0f - WD_FW);
    const __fp16 lr0 = (__fp16)(LR_FW[0] * Q_SCALE);
    const __fp16 lr1 = (__fp16)(LR_FW[1] * Q_SCALE);
    const __fp16 lr2 = (__fp16)(LR_FW[2] * Q_SCALE);
    const __fp16 lr3 = (__fp16)(LR_FW[3] * Q_SCALE);
    const __fp16 lr4 = (__fp16)(LR_FW[4] * Q_SCALE);

    for (size_t sc_start = 0; sc_start < L; sc_start += SC_STEPS) {
        size_t sc_len = (L - sc_start > SC_STEPS) ? SC_STEPS : (L - sc_start);
        u32 nw[4], x[4];
        for (int s = 0; s < 4; s++) nw[s] = rd32(pay + pos + s * 4);
        for (int s = 0; s < 4; s++) x[s]  = rd32(pay + pos + 16 + s * 4);
        const u16 *r_ptr[4];
        size_t off = pos + 32;
        for (int s = 0; s < 4; s++) {
            r_ptr[s] = (const u16 *)(pay + off);
            off += (size_t)nw[s] * 2;
        }
        pos = off;

        for (size_t j = 0; j < sc_len; j++) {
            size_t t = sc_start + j;
            int run_bb = (t < BB_WARMUP);
            int upd_gate = (t < 64) || ((t & 7) == 0);

            int hi[4], lo[4];
            u32 ctx[4][N_FW];
            float16x8_t bb_h[4][4];
            float16x8_t bb_lg_hi[4][2];

            /* ---- HIGH NIBBLE ---- */
            int8_t gwh[N_FW];
            int sum_gwh = 0;
            for (int k = 0; k < N_FW; k++) {
                gwh[k] = quant_gw(fw->w_hi[k + 1]);
                sum_gwh += gwh[k];
            }
            float w0_hi_f = run_bb ? relu_w(fw->w_hi[0]) : 0.0f;
            int active_hi = (sum_gwh > 0) || (w0_hi_f > 0.0f);

            if (__builtin_expect(!active_hi && !upd_gate, 0)) {
                for (int s = 0; s < 4; s++) {
                    u32 xs = x[s];
                    u32 v = xs & (TFREQ - 1u);
                    hi[s] = (int)(v >> 8);
                    xs = 256u * (xs >> PREC) + (v & 255u);
                    u32 need = (xs < RANS_L);
                    u32 w = (u32)(*r_ptr[s]);
                    xs = need ? ((xs << 16) | w) : xs;
                    r_ptr[s] += need;
                    x[s] = xs;
                }
            } else {
                int8x8_t vg0 = vdup_n_s8(gwh[0]), vg1 = vdup_n_s8(gwh[1]), vg2 = vdup_n_s8(gwh[2]),
                         vg3 = vdup_n_s8(gwh[3]), vg4 = vdup_n_s8(gwh[4]);
                int8x16_t vq0 = vdupq_n_s8(gwh[0]), vq1 = vdupq_n_s8(gwh[1]), vq2 = vdupq_n_s8(gwh[2]),
                          vq3 = vdupq_n_s8(gwh[3]), vq4 = vdupq_n_s8(gwh[4]);
                float16x8_t bhi0 = vld1q_f16(fw->bias_hi + 0);
                float16x8_t bhi1 = vld1q_f16(fw->bias_hi + 8);
                __fp16 w0h = (__fp16)w0_hi_f;

                int8x16_t r_hi[4][N_FW];
                u32 slot_hi[4][N_FW];
                float16x8_t m0[4], m1[4];

                for (int s = 0; s < 4; s++) {
                    compute_ctx5(h8[s], ctx[s]);
                    slot_hi[s][0] = ctx[s][0];
                    slot_hi[s][1] = ctx[s][1] & HI1_MASK;
                    slot_hi[s][2] = ctx[s][2] & HI2_MASK;
                    slot_hi[s][3] = ctx[s][3] & HI3_MASK;
                    slot_hi[s][4] = ctx[s][4] & HI4_MASK;

                    int8x16_t v0 = vld1q_s8(fw->hi0 + slot_hi[s][0] * 16);
                    int8x16_t v1 = vld1q_s8(fw->hi1 + slot_hi[s][1] * 16);
                    int8x16_t v2 = vld1q_s8(fw->hi2 + slot_hi[s][2] * 16);
                    int8x16_t v3 = vld1q_s8(fw->hi3 + slot_hi[s][3] * 16);
                    int8x16_t v4 = vld1q_s8(fw->hi4 + slot_hi[s][4] * 16);
                    r_hi[s][0] = v0; r_hi[s][1] = v1; r_hi[s][2] = v2; r_hi[s][3] = v3; r_hi[s][4] = v4;

                    int16x8_t a0 = vmull_s8(vget_low_s8(v0), vg0);
                    int16x8_t a1 = vmull_high_s8(v0, vq0);
                    a0 = vmlal_s8(a0, vget_low_s8(v1), vg1);
                    a1 = vmlal_high_s8(a1, v1, vq1);
                    a0 = vmlal_s8(a0, vget_low_s8(v2), vg2);
                    a1 = vmlal_high_s8(a1, v2, vq2);
                    a0 = vmlal_s8(a0, vget_low_s8(v3), vg3);
                    a1 = vmlal_high_s8(a1, v3, vq3);
                    a0 = vmlal_s8(a0, vget_low_s8(v4), vg4);
                    a1 = vmlal_high_s8(a1, v4, vq4);

                    m0[s] = vaddq_f16(bhi0, vcvtq_n_f16_s16(a0, 8));
                    m1[s] = vaddq_f16(bhi1, vcvtq_n_f16_s16(a1, 8));
                    if (run_bb) {
                        u64 h = h8[s];
                        backbone_forward_hi(bb, (int)(h & 0xFF), (int)((h >> 8) & 0xFF),
                                            (int)((h >> 16) & 0xFF), (int)((h >> 24) & 0xFF),
                                            bb_h[s], bb_lg_hi[s]);
                        m0[s] = vfmaq_n_f16(m0[s], bb_lg_hi[s][0], w0h);
                        m1[s] = vfmaq_n_f16(m1[s], bb_lg_hi[s][1], w0h);
                    }
                }

                float16x8_t pf[4][2];
                u32 freq[4];
                if (__builtin_expect(!active_hi, 0)) {
                    for (int s = 0; s < 4; s++) {
                        pf[s][0] = v_unif; pf[s][1] = v_unif; freq[s] = 256u;
                        u32 xs = x[s];
                        u32 v = xs & (TFREQ - 1u);
                        hi[s] = (int)(v >> 8);
                        xs = 256u * (xs >> PREC) + (v & 255u);
                        u32 need = (xs < RANS_L);
                        u32 w = (u32)(*r_ptr[s]);
                        xs = need ? ((xs << 16) | w) : xs;
                        r_ptr[s] += need;
                        x[s] = xs;
                    }
                } else {
                    u16 cum[4][17];
                    uint16x8_t q0[4], q1[4];
                    for (int s = 0; s < 4; s++) {
                        neon_softmax_quantize_fast(m0[s], m1[s], pf[s], &q0[s], &q1[s], cum[s]);
                    }
                    for (int s = 0; s < 4; s++) {
                        hi[s] = neon_rans_decode_sym(&x[s], &r_ptr[s], q0[s], q1[s], cum[s], &freq[s]);
                    }
                }

                float lrg = (t < 64) ? LR_GATE : LR_GATE * 2.0f;
                for (int s = 0; s < 4; s++) {
                    if (freq[s] <= SKIP_THRESH || upd_gate) {
                        float16x8_t g0 = vsubq_f16(pf[s][0], vld1q_f16(ONE_HOT_F16[hi[s]] + 0));
                        float16x8_t g1 = vsubq_f16(pf[s][1], vld1q_f16(ONE_HOT_F16[hi[s]] + 8));
                        if (active_hi)
                            update_bias_row(fw->bias_hi, g0, g1, (__fp16)LR_BIAS, (__fp16)0.995f);
                        if (upd_gate) {
                            if (run_bb) {
                                float d = dot_f16(g0, g1, bb_lg_hi[s][0], bb_lg_hi[s][1]);
                                float nw = fw->w_hi[0] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                                if (nw < -0.30f) nw = -0.30f;
                                if (nw > 3.125f) nw = 3.125f;
                                fw->w_hi[0] = nw;
                            }
                            for (int k = 0; k < N_FW; k++) {
                                float d = dot_f16_s8(g0, g1, r_hi[s][k]);
                                float nw = fw->w_hi[k + 1] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                                if (nw < -0.30f) nw = -0.30f;
                                if (nw > 3.125f) nw = 3.125f;
                                fw->w_hi[k + 1] = nw;
                            }
                        }
                        if (freq[s] <= SKIP_THRESH) {
                            update_s8_row(fw->hi0 + slot_hi[s][0] * 16, g0, g1, lr0, decay);
                            update_s8_row(fw->hi1 + slot_hi[s][1] * 16, g0, g1, lr1, decay);
                            update_s8_row(fw->hi2 + slot_hi[s][2] * 16, g0, g1, lr2, decay);
                            update_s8_row(fw->hi3 + slot_hi[s][3] * 16, g0, g1, lr3, decay);
                            update_s8_row(fw->hi4 + slot_hi[s][4] * 16, g0, g1, lr4, decay);
                        }
                    }
                }
            }

            /* ---- LOW NIBBLE ---- */
            int8_t gwl[N_FW];
            int sum_gwl = 0;
            for (int k = 0; k < N_FW; k++) {
                gwl[k] = quant_gw(fw->w_lo[k + 1]);
                sum_gwl += gwl[k];
            }
            float w0_lo_f = run_bb ? relu_w(fw->w_lo[0]) : 0.0f;
            int active_lo = (sum_gwl > 0) || (w0_lo_f > 0.0f);

            if (__builtin_expect(!active_lo && !upd_gate, 0)) {
                for (int s = 0; s < 4; s++) {
                    u32 xs = x[s];
                    u32 v = xs & (TFREQ - 1u);
                    lo[s] = (int)(v >> 8);
                    xs = 256u * (xs >> PREC) + (v & 255u);
                    u32 need = (xs < RANS_L);
                    u32 w = (u32)(*r_ptr[s]);
                    xs = need ? ((xs << 16) | w) : xs;
                    r_ptr[s] += need;
                    x[s] = xs;
                }
            } else {
                int8x8_t vg0 = vdup_n_s8(gwl[0]), vg1 = vdup_n_s8(gwl[1]), vg2 = vdup_n_s8(gwl[2]),
                         vg3 = vdup_n_s8(gwl[3]), vg4 = vdup_n_s8(gwl[4]);
                int8x16_t vq0 = vdupq_n_s8(gwl[0]), vq1 = vdupq_n_s8(gwl[1]), vq2 = vdupq_n_s8(gwl[2]),
                          vq3 = vdupq_n_s8(gwl[3]), vq4 = vdupq_n_s8(gwl[4]);
                float16x8_t blo0 = vld1q_f16(fw->bias_lo + 0);
                float16x8_t blo1 = vld1q_f16(fw->bias_lo + 8);
                __fp16 w0l = (__fp16)w0_lo_f;

                int8x16_t r_lo[4][N_FW];
                u32 slot_lo[4][N_FW];
                float16x8_t m0[4], m1[4];
                float16x8_t bb_lg_lo[4][2];

                if (!active_hi && !upd_gate) {
                    for (int s = 0; s < 4; s++) compute_ctx5(h8[s], ctx[s]);
                }

                for (int s = 0; s < 4; s++) {
                    u32 hi_mix = (u32)hi[s] * 0x9e3779b9u;
                    slot_lo[s][0] = (ctx[s][0] << 4) | (u32)hi[s];
                    slot_lo[s][1] = (ctx[s][1] ^ hi_mix) & LO1_MASK;
                    slot_lo[s][2] = (ctx[s][2] ^ hi_mix) & LO2_MASK;
                    slot_lo[s][3] = (ctx[s][3] ^ hi_mix) & LO3_MASK;
                    slot_lo[s][4] = (ctx[s][4] ^ hi_mix) & LO4_MASK;

                    int8x16_t v0 = vld1q_s8(fw->lo0 + slot_lo[s][0] * 16);
                    int8x16_t v1 = vld1q_s8(fw->lo1 + slot_lo[s][1] * 16);
                    int8x16_t v2 = vld1q_s8(fw->lo2 + slot_lo[s][2] * 16);
                    int8x16_t v3 = vld1q_s8(fw->lo3 + slot_lo[s][3] * 16);
                    int8x16_t v4 = vld1q_s8(fw->lo4 + slot_lo[s][4] * 16);
                    r_lo[s][0] = v0; r_lo[s][1] = v1; r_lo[s][2] = v2; r_lo[s][3] = v3; r_lo[s][4] = v4;

                    int16x8_t a0 = vmull_s8(vget_low_s8(v0), vg0);
                    int16x8_t a1 = vmull_high_s8(v0, vq0);
                    a0 = vmlal_s8(a0, vget_low_s8(v1), vg1);
                    a1 = vmlal_high_s8(a1, v1, vq1);
                    a0 = vmlal_s8(a0, vget_low_s8(v2), vg2);
                    a1 = vmlal_high_s8(a1, v2, vq2);
                    a0 = vmlal_s8(a0, vget_low_s8(v3), vg3);
                    a1 = vmlal_high_s8(a1, v3, vq3);
                    a0 = vmlal_s8(a0, vget_low_s8(v4), vg4);
                    a1 = vmlal_high_s8(a1, v4, vq4);

                    m0[s] = vaddq_f16(blo0, vcvtq_n_f16_s16(a0, 8));
                    m1[s] = vaddq_f16(blo1, vcvtq_n_f16_s16(a1, 8));
                    if (run_bb) {
                        backbone_forward_lo(bb, bb_h[s], hi[s], bb_lg_lo[s]);
                        m0[s] = vfmaq_n_f16(m0[s], bb_lg_lo[s][0], w0l);
                        m1[s] = vfmaq_n_f16(m1[s], bb_lg_lo[s][1], w0l);
                    }
                }

                float16x8_t pf[4][2];
                u32 freq[4];
                if (__builtin_expect(!active_lo, 0)) {
                    for (int s = 0; s < 4; s++) {
                        pf[s][0] = v_unif; pf[s][1] = v_unif; freq[s] = 256u;
                        u32 xs = x[s];
                        u32 v = xs & (TFREQ - 1u);
                        lo[s] = (int)(v >> 8);
                        xs = 256u * (xs >> PREC) + (v & 255u);
                        u32 need = (xs < RANS_L);
                        u32 w = (u32)(*r_ptr[s]);
                        xs = need ? ((xs << 16) | w) : xs;
                        r_ptr[s] += need;
                        x[s] = xs;
                    }
                } else {
                    u16 cum[4][17];
                    uint16x8_t q0[4], q1[4];
                    for (int s = 0; s < 4; s++) {
                        neon_softmax_quantize_fast(m0[s], m1[s], pf[s], &q0[s], &q1[s], cum[s]);
                    }
                    for (int s = 0; s < 4; s++) {
                        lo[s] = neon_rans_decode_sym(&x[s], &r_ptr[s], q0[s], q1[s], cum[s], &freq[s]);
                    }
                }

                float lrg = (t < 64) ? LR_GATE : LR_GATE * 2.0f;
                for (int s = 0; s < 4; s++) {
                    if (freq[s] <= SKIP_THRESH || upd_gate) {
                        float16x8_t g0 = vsubq_f16(pf[s][0], vld1q_f16(ONE_HOT_F16[lo[s]] + 0));
                        float16x8_t g1 = vsubq_f16(pf[s][1], vld1q_f16(ONE_HOT_F16[lo[s]] + 8));
                        if (active_lo)
                            update_bias_row(fw->bias_lo, g0, g1, (__fp16)LR_BIAS, (__fp16)0.995f);
                        if (upd_gate) {
                            if (run_bb) {
                                float d = dot_f16(g0, g1, bb_lg_lo[s][0], bb_lg_lo[s][1]);
                                float nw = fw->w_lo[0] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                                if (nw < -0.30f) nw = -0.30f;
                                if (nw > 3.125f) nw = 3.125f;
                                fw->w_lo[0] = nw;
                            }
                            for (int k = 0; k < N_FW; k++) {
                                float d = dot_f16_s8(g0, g1, r_lo[s][k]);
                                float nw = fw->w_lo[k + 1] * (1.0f - WD_GATE) - lrg * d - L1_GATE;
                                if (nw < -0.30f) nw = -0.30f;
                                if (nw > 3.125f) nw = 3.125f;
                                fw->w_lo[k + 1] = nw;
                            }
                        }
                        if (freq[s] <= SKIP_THRESH) {
                            update_s8_row(fw->lo0 + slot_lo[s][0] * 16, g0, g1, lr0, decay);
                            update_s8_row(fw->lo1 + slot_lo[s][1] * 16, g0, g1, lr1, decay);
                            update_s8_row(fw->lo2 + slot_lo[s][2] * 16, g0, g1, lr2, decay);
                            update_s8_row(fw->lo3 + slot_lo[s][3] * 16, g0, g1, lr3, decay);
                            update_s8_row(fw->lo4 + slot_lo[s][4] * 16, g0, g1, lr4, decay);
                        }
                    }
                }
            }

            for (int s = 0; s < 4; s++) {
                u8 b = (u8)((hi[s] << 4) | lo[s]);
                dst[s][t] = b;
                h8[s] = (h8[s] << 8) | (u64)b;
            }
        }
    }
}

/* ==================== Parallel Drivers ==================== */
static int n_threads_for(size_t nb) {
    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    if (nc < 1) nc = 1;
    if ((size_t)nc > nb) nc = (long)nb;
    return (int)nc;
}

typedef struct {
    const Model *m;
    const u8    *src;
    size_t       n, block_size, nb;
    OutBuf      *blocks;
    size_t      *next_b;
    pthread_mutex_t *mtx;
} CTask;

static void *cworker(void *a) {
    CTask *t = (CTask *)a;
    WorkerState *ws = (WorkerState *)xmalloc64(sizeof(WorkerState));
    for (int s = 0; s < 4; s++) {
        ws->sym_buf[s]      = (u32 *)xmalloc64((size_t)SC_STEPS * 2 * sizeof(u32));
        ws->rans_scratch[s] = (u16 *)xmalloc64(((size_t)SC_STEPS * 2 + 16) * sizeof(u16));
    }
    for (;;) {
        pthread_mutex_lock(t->mtx);
        size_t b = (*t->next_b)++;
        pthread_mutex_unlock(t->mtx);
        if (b >= t->nb) break;
        size_t off = b * t->block_size;
        size_t len = (t->n - off > t->block_size) ? t->block_size : (t->n - off);
        compress_block(t->m, ws, t->src + off, len, &t->blocks[b]);
    }
    for (int s = 0; s < 4; s++) { free(ws->rans_scratch[s]); free(ws->sym_buf[s]); }
    free(ws);
    return NULL;
}

typedef struct {
    const Model *m;
    const OutBuf *blocks;
    size_t       n, block_size, nb;
    u8          *dst;
    size_t      *next_b;
    pthread_mutex_t *mtx;
} DTask;

static void *dworker(void *a) {
    DTask *t = (DTask *)a;
    FWState *fw = (FWState *)xmalloc64(sizeof(FWState));
    for (;;) {
        pthread_mutex_lock(t->mtx);
        size_t b = (*t->next_b)++;
        pthread_mutex_unlock(t->mtx);
        if (b >= t->nb) break;
        size_t off = b * t->block_size;
        size_t len = (t->n - off > t->block_size) ? t->block_size : (t->n - off);
        decompress_block(t->m, fw, t->blocks[b].buf, t->blocks[b].len, len, t->dst + off);
    }
    free(fw);
    return NULL;
}

static size_t compress_parallel(const Model *m, const u8 *src, size_t n, OutBuf **out_blocks, size_t *out_nb) {
    size_t nb = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (nb == 0) nb = 1;
    OutBuf *blocks = (OutBuf *)calloc(nb, sizeof(OutBuf));
    int nt = n_threads_for(nb);
    size_t next_b = 0;
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    CTask task = { m, src, n, BLOCK_SIZE, nb, blocks, &next_b, &mtx };
    pthread_t *th = (pthread_t *)xmalloc((size_t)nt * sizeof(pthread_t));
    for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, cworker, &task);
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    free(th);
    pthread_mutex_destroy(&mtx);

    size_t total = 4 + nb * 8;
    for (size_t i = 0; i < nb; i++) total += blocks[i].len;
    *out_blocks = blocks;
    *out_nb = nb;
    return total;
}

static void decompress_parallel(const Model *m, const OutBuf *blocks, size_t nb, size_t n, u8 *dst) {
    int nt = n_threads_for(nb);
    size_t next_b = 0;
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    DTask task = { m, blocks, n, BLOCK_SIZE, nb, dst, &next_b, &mtx };
    pthread_t *th = (pthread_t *)xmalloc((size_t)nt * sizeof(pthread_t));
    for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, dworker, &task);
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    free(th);
    pthread_mutex_destroy(&mtx);
}

/* ==================== Benchmark Driver ==================== */
static const char *CORPUS_FILES[7] = {
    "code.src",
    "docs.md",
    "telemetry.json",
    "arm64.bin",
    "image.ppm",
    "random.bin",
    "large_mixed.bin"
};

static void bench_one(const Model *m, const char *dir, const char *name,
                      size_t *tot_raw, size_t *tot_comp, double *tot_tc, double *tot_td,
                      int include_in_agg) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    size_t n = 0;
    u8 *src = read_file_all(path, &n);
    if (!src) { fprintf(stderr, "cannot read %s\n", path); exit(1); }

    OutBuf *blocks = NULL;
    size_t nb = 0;
    double t0 = now_sec();
    size_t comp_bytes = compress_parallel(m, src, n, &blocks, &nb);
    double tc = now_sec() - t0;

    u8 *dec = (u8 *)xmalloc(n);
    double t1 = now_sec();
    decompress_parallel(m, blocks, nb, n, dec);
    double td = now_sec() - t1;

    int ok = (memcmp(src, dec, n) == 0);
    double ratio = 100.0 * (double)comp_bytes / (double)n;
    double enc_mbs = ((double)n / 1e6) / tc;
    double dec_mbs = ((double)n / 1e6) / td;

    printf("%-16s %10zu -> %10zu (%6.2f%%) | enc %6.1f MB/s | dec %6.1f MB/s | %s\n",
           name, n, comp_bytes, ratio, enc_mbs, dec_mbs, ok ? "EXACT" : "MISMATCH!");

    if (!ok) {
        for (size_t i = 0; i < n; i++) {
            if (src[i] != dec[i]) {
                fprintf(stderr, "  first diff at byte %zu: src=0x%02x dec=0x%02x\n", i, src[i], dec[i]);
                break;
            }
        }
        exit(1);
    }

    if (include_in_agg) {
        *tot_raw  += n;
        *tot_comp += comp_bytes;
        *tot_tc   += tc;
        *tot_td   += td;
    }

    for (size_t i = 0; i < nb; i++) free(blocks[i].buf);
    free(blocks);
    free(dec);
    free(src);
}

int main(int argc, char **argv) {
    init_tables();
    const char *model_path = "/Users/wsb/lp-gz/models/neon_slm.bin";
    const char *corpus_dir = "/Users/wsb/lp-gz/bench/corpus";

    Model *m = model_load(model_path);

    printf("NeonFW-SLM 4-Way Interleaved rANS v2 (4-Stream Lockstep + vmlal_s8 + Branchless rANS)\n");
    printf("FWState size/thread: %zu bytes (%.1f KB) | cores=%ld | BLOCK_SIZE=%u | SC_STEPS=%u\n\n",
           sizeof(FWState), sizeof(FWState) / 1024.0, sysconf(_SC_NPROCESSORS_ONLN),
           BLOCK_SIZE, SC_STEPS);

    if (argc >= 3 && strcmp(argv[1], "file") == 0) {
        size_t tr = 0, tc_b = 0; double tc = 0, td = 0;
        bench_one(m, corpus_dir, argv[2], &tr, &tc_b, &tc, &td, 1);
        free(m);
        return 0;
    }

    size_t tot_raw = 0, tot_comp = 0;
    double tot_tc = 0.0, tot_td = 0.0;
    size_t all_raw = 0, all_comp = 0;
    double all_tc = 0.0, all_td = 0.0;

    for (int i = 0; i < 7; i++) {
        int is_rand = (strcmp(CORPUS_FILES[i], "random.bin") == 0);
        size_t r = 0, c = 0; double tc = 0, td = 0;
        bench_one(m, corpus_dir, CORPUS_FILES[i], &r, &c, &tc, &td, 1);
        all_raw += r; all_comp += c; all_tc += tc; all_td += td;
        if (!is_rand) { tot_raw += r; tot_comp += c; tot_tc += tc; tot_td += td; }
    }

    printf("------------------------------------------------------------------------------------\n");
    printf("CORE (excl rand) %10zu -> %10zu (%6.2f%%) | enc %6.1f MB/s | dec %6.1f MB/s\n",
           tot_raw, tot_comp, 100.0 * (double)tot_comp / (double)tot_raw,
           ((double)tot_raw / 1e6) / tot_tc, ((double)tot_raw / 1e6) / tot_td);
    printf("ALL 7 FILES      %10zu -> %10zu (%6.2f%%) | enc %6.1f MB/s | dec %6.1f MB/s\n",
           all_raw, all_comp, 100.0 * (double)all_comp / (double)all_raw,
           ((double)all_raw / 1e6) / all_tc, ((double)all_raw / 1e6) / all_td);

    free(m);
    return 0;
}
