/*
 * bench_neon.c — Verification and microbenchmark suite for cli/neon_kernels.h.
 *
 * Build:
 *   clang -O3 -march=native -fno-fast-math -Wall -Wextra -o cli/bench_neon cli/bench_neon.c -lm -lpthread
 * Run:
 *   ./cli/bench_neon [models/neon_slm.bin]
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <unistd.h>

#include "neon_kernels.h"

#define BENCH_PREC  LPGZ_PREC
#define BENCH_TFREQ LPGZ_TFREQ

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static uint64_t rng_state = 0x853c49e6748fea9bull;
static uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1Dull) >> 32);
}
static float rand_f32(float lo, float hi) {
    float u = (float)(xorshift32() & 0xFFFFFFu) / (float)0x1000000u;
    return lo + u * (hi - lo);
}

/* ------------------------------ Model Loader ------------------------------ */
static int load_neon_model(const char *path, NeonModel *m) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (n < 20) { fclose(f); return 0; }
    uint8_t *buf = malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) { free(buf); fclose(f); return 0; }
    fclose(f);
    if (memcmp(buf, "NSLM0001", 8) != 0) { free(buf); return 0; }
    uint32_t d_emb = rd32(buf + 8), d_hid = rd32(buf + 12), n_t = rd32(buf + 16);
    if (d_emb != 16 || d_hid != 32 || n_t != 12) { free(buf); return 0; }

    float *slots[12];
    size_t off = 20;
    for (int i = 0; i < 12; i++) {
        uint32_t nf = rd32(buf + off); off += 4;
        if (posix_memalign((void **)&slots[i], 64, (size_t)nf * 4) != 0) { free(buf); return 0; }
        memcpy(slots[i], buf + off, (size_t)nf * 4);
        off += (size_t)nf * 4;
    }
    free(buf);
    m->e1 = slots[0]; m->e2 = slots[1]; m->e3 = slots[2]; m->e4 = slots[3]; m->ed = slots[4];
    m->fc1_w = slots[5]; m->fc1_b = slots[6];
    m->hi_w = slots[7]; m->hi_b = slots[8]; m->hi_emb = slots[9];
    m->lo_w = slots[10]; m->lo_b = slots[11];
    return 1;
}

static void init_random_model(NeonModel *m) {
    const size_t sizes[12] = {
        256*16, 256*16, 256*16, 256*16, 256*16,
        32*16, 32, 16*32, 16, 16*32, 16*32, 16
    };
    float *slots[12];
    for (int i = 0; i < 12; i++) {
        posix_memalign((void **)&slots[i], 64, sizes[i] * sizeof(float));
        for (size_t j = 0; j < sizes[i]; j++) slots[i][j] = rand_f32(-0.5f, 0.5f);
    }
    m->e1 = slots[0]; m->e2 = slots[1]; m->e3 = slots[2]; m->e4 = slots[3]; m->ed = slots[4];
    m->fc1_w = slots[5]; m->fc1_b = slots[6];
    m->hi_w = slots[7]; m->hi_b = slots[8]; m->hi_emb = slots[9];
    m->lo_w = slots[10]; m->lo_b = slots[11];
}

static void free_neon_model(NeonModel *m) {
    free(m->e1); free(m->e2); free(m->e3); free(m->e4); free(m->ed);
    free(m->fc1_w); free(m->fc1_b);
    free(m->hi_w); free(m->hi_b); free(m->hi_emb);
    free(m->lo_w); free(m->lo_b);
}

/* ------------------------------ Scalar Reference (from lpgz.c) ------------------------------ */
static inline float silu_ref(float v) { return v / (1.0f + expf(-v)); }

static void model_context_ref(const NeonModel *m, int p1, int p2, int p3, int p4, float *z, float *h) {
    int delta = (p1 - p2) & 255;
    const float *a = m->e1 + p1 * 16, *b = m->e2 + p2 * 16, *c = m->e3 + p3 * 16,
                *d = m->e4 + p4 * 16, *e = m->ed + delta * 16;
    for (int i = 0; i < 16; i++) z[i] = a[i] + b[i] + c[i] + d[i] + e[i];
    for (int j = 0; j < 32; j++) {
        float acc = m->fc1_b[j];
        const float *w = m->fc1_w + j * 16;
        for (int i = 0; i < 16; i++) acc += w[i] * z[i];
        h[j] = silu_ref(acc);
    }
}

static void model_hi_logits_ref(const NeonModel *m, const float *h, float *lg) {
    for (int k = 0; k < 16; k++) {
        float acc = m->hi_b[k];
        const float *w = m->hi_w + k * 32;
        for (int j = 0; j < 32; j++) acc += w[j] * h[j];
        lg[k] = acc;
    }
}

static void model_lo_logits_ref(const NeonModel *m, const float *h, int hi, float *lg) {
    float g[32];
    for (int j = 0; j < 32; j++) g[j] = silu_ref(h[j] + m->hi_emb[hi * 32 + j]);
    for (int k = 0; k < 16; k++) {
        float acc = m->lo_b[k];
        const float *w = m->lo_w + k * 32;
        for (int j = 0; j < 32; j++) acc += w[j] * g[j];
        lg[k] = acc;
    }
}

static void softmax_quantize_ref(const float *lg, uint32_t *cum) {
    float mx = lg[0];
    for (int i = 1; i < 16; i++) if (lg[i] > mx) mx = lg[i];
    float p[16], sum = 0.0f, scaled[16];
    uint32_t freq[16], total = 0;
    for (int i = 0; i < 16; i++) { p[i] = expf(lg[i] - mx); sum += p[i]; }
    for (int i = 0; i < 16; i++) {
        p[i] /= sum;
        scaled[i] = p[i] * (float)(BENCH_TFREQ - 16);
        freq[i] = 1u + (uint32_t)scaled[i];
        total += freq[i];
    }
    uint32_t leftover = BENCH_TFREQ - total;
    int idx[16];
    for (int i = 0; i < 16; i++) idx[i] = i;
    for (int i = 0; i < 16; i++)
        for (int j = i + 1; j < 16; j++) {
            float fi = scaled[idx[i]] - floorf(scaled[idx[i]]);
            float fj = scaled[idx[j]] - floorf(scaled[idx[j]]);
            if (fj > fi) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
        }
    for (uint32_t i = 0; i < leftover; i++) freq[idx[i]] += 1;
    cum[0] = 0;
    for (int i = 0; i < 16; i++) cum[i + 1] = cum[i] + freq[i];
}

/* ------------------------------ Verification ------------------------------ */
static int verify_expf_and_silu(void) {
    double max_rel_exp = 0.0, max_abs_silu = 0.0;
    for (int i = 0; i <= 40000; i += 4) {
        float x[4], y_exp[4], y_silu[4];
        for (int k = 0; k < 4; k++) x[k] = -80.0f + 90.0f * (float)(i + k) / 40004.0f;
        vst1q_f32(y_exp, neon_expf4(vld1q_f32(x)));
        for (int k = 0; k < 4; k++) {
            double ref = (double)expf(x[k]);
            if (ref > 1e-35) {
                double rel = fabs((double)y_exp[k] - ref) / ref;
                if (rel > max_rel_exp) max_rel_exp = rel;
            }
        }
        for (int k = 0; k < 4; k++) x[k] = -20.0f + 40.0f * (float)(i + k) / 40004.0f;
        vst1q_f32(y_silu, neon_silu4(vld1q_f32(x)));
        for (int k = 0; k < 4; k++) {
            double ref = (double)silu_ref(x[k]);
            double abs_e = fabs((double)y_silu[k] - ref);
            if (abs_e > max_abs_silu) max_abs_silu = abs_e;
        }
    }
    int ok = (max_rel_exp < 1e-5) && (max_abs_silu < 1e-5);
    printf("[VERIFY] neon_expf4 max_rel_err = %.3e | neon_silu4 max_abs_err = %.3e | %s\n",
           max_rel_exp, max_abs_silu, ok ? "PASS" : "FAIL");
    return ok;
}

static int verify_softmax_quantize(const NeonModel *m) {
    const int N_TESTS = 200000;
    int failures = 0;
    double kl_neon_sum = 0.0, kl_ref_sum = 0.0;
    double max_p_err = 0.0;

    for (int t = 0; t < N_TESTS; t++) {
        float lg[16];
        if (t == 0) {
            /* All zeros (uniform) */
            for (int i = 0; i < 16; i++) lg[i] = 0.0f;
        } else if (t == 1) {
            /* All identical large negative */
            for (int i = 0; i < 16; i++) lg[i] = -100.0f;
        } else if (t == 2) {
            /* Extreme delta (one huge peak) */
            for (int i = 0; i < 16; i++) lg[i] = (i == 7) ? 50.0f : -50.0f;
        } else if (t == 3) {
            /* Two equal peaks */
            for (int i = 0; i < 16; i++) lg[i] = (i == 3 || i == 11) ? 20.0f : -20.0f;
        } else if (t < 10000) {
            /* Real model logits */
            float z[16], h[32];
            int p1 = t & 255, p2 = (t * 7) & 255, p3 = (t * 31) & 255, p4 = (t * 127) & 255;
            model_context_neon(m, p1, p2, p3, p4, z, h);
            if (t & 1) model_hi_logits_neon(m, h, lg);
            else       model_lo_logits_neon(m, h, (t >> 1) & 15, lg);
        } else {
            /* Random logits across wide dynamic ranges */
            float scale = (t % 5 == 0) ? 40.0f : ((t % 5 == 1) ? 0.05f : 6.0f);
            float bias  = (t % 3 == 0) ? -25.0f : ((t % 3 == 1) ? 25.0f : 0.0f);
            for (int i = 0; i < 16; i++) lg[i] = bias + rand_f32(-scale, scale);
        }

        uint32_t cum1[17], cum2[17];
        float p_neon[16];
        softmax_quantize_probs_neon(lg, cum1, p_neon);
        softmax_quantize_neon(lg, cum2);

        /* Check invariants & determinism */
        if (cum1[0] != 0 || cum1[16] != BENCH_TFREQ) failures++;
        for (int i = 0; i < 16; i++) {
            if (cum1[i + 1] <= cum1[i]) failures++;
            if (cum1[i] != cum2[i]) failures++;
        }
        if (cum1[16] != cum2[16]) failures++;

        /* Compare accuracy vs double-precision reference softmax on first 20k */
        if (t < 20000) {
            double mx = lg[0];
            for (int i = 1; i < 16; i++) if (lg[i] > mx) mx = lg[i];
            double pe[16], s = 0.0;
            for (int i = 0; i < 16; i++) { pe[i] = exp((double)lg[i] - mx); s += pe[i]; }
            for (int i = 0; i < 16; i++) {
                pe[i] /= s;
                double err = fabs((double)p_neon[i] - pe[i]);
                if (err > max_p_err) max_p_err = err;
            }
            uint32_t cum_ref[17];
            softmax_quantize_ref(lg, cum_ref);
            for (int i = 0; i < 16; i++) {
                if (pe[i] > 1e-12) {
                    double qn = (double)(cum1[i + 1] - cum1[i]) / (double)BENCH_TFREQ;
                    double qr = (double)(cum_ref[i + 1] - cum_ref[i]) / (double)BENCH_TFREQ;
                    kl_neon_sum += pe[i] * log2(pe[i] / qn);
                    kl_ref_sum  += pe[i] * log2(pe[i] / qr);
                }
            }
        }
    }
    double avg_kl_neon = kl_neon_sum / 20000.0;
    double avg_kl_ref  = kl_ref_sum  / 20000.0;
    int ok = (failures == 0) && (max_p_err < 1e-5);
    printf("[VERIFY] softmax_quantize_neon (%d tests): failures=%d max_p_err=%.3e "
           "avg_KL(neon=%.6f bpb vs ref=%.6f bpb) | %s\n",
           N_TESTS, failures, max_p_err, avg_kl_neon, avg_kl_ref, ok ? "PASS" : "FAIL");
    return ok;
}

static int verify_backbone_and_fw(const NeonModel *m) {
    double max_h_err = 0.0, max_hi_err = 0.0, max_lo_err = 0.0;
    for (int t = 0; t < 2000; t++) {
        int p1 = xorshift32() & 255, p2 = xorshift32() & 255;
        int p3 = xorshift32() & 255, p4 = xorshift32() & 255;
        int hi = xorshift32() & 15;
        float z_ref[16], h_ref[32], hi_ref[16], lo_ref[16];
        float z_neo[16], h_neo[32], hi_neo[16], lo_neo[16];

        model_context_ref(m, p1, p2, p3, p4, z_ref, h_ref);
        model_context_neon(m, p1, p2, p3, p4, z_neo, h_neo);
        model_hi_logits_ref(m, h_ref, hi_ref);
        model_hi_logits_neon(m, h_neo, hi_neo);
        model_lo_logits_ref(m, h_ref, hi, lo_ref);
        model_lo_logits_neon(m, h_neo, hi, lo_neo);

        for (int i = 0; i < 32; i++) {
            double e = fabs((double)h_ref[i] - (double)h_neo[i]);
            if (e > max_h_err) max_h_err = e;
        }
        for (int i = 0; i < 16; i++) {
            double e1 = fabs((double)hi_ref[i] - (double)hi_neo[i]);
            double e2 = fabs((double)lo_ref[i] - (double)lo_neo[i]);
            if (e1 > max_hi_err) max_hi_err = e1;
            if (e2 > max_lo_err) max_lo_err = e2;
        }
    }

    /* Verify fast-weight mixer + SGD + gate updates */
    float base[16], w_neo[4][16], w_ref[4][16], p[16], out_neo[16], out_ref[16];
    float g_neo[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    float g_ref[4] = {0.4f, 0.3f, 0.2f, 0.1f};
    float lr_w[4]  = {0.15f, 0.12f, 0.08f, 0.05f};
    float lr_g = 0.02f;
    for (int i = 0; i < 16; i++) {
        base[i] = rand_f32(-2.0f, 2.0f);
        for (int k = 0; k < 4; k++) w_neo[k][i] = w_ref[k][i] = rand_f32(-1.0f, 1.0f);
    }

    double max_fw_err = 0.0, max_gate_err = 0.0;
    for (int step = 0; step < 500; step++) {
        int y = xorshift32() & 15;
        fw_logit_mix4_neon(out_neo, base, 1.0f,
                           w_neo[0], g_neo[0], w_neo[1], g_neo[1],
                           w_neo[2], g_neo[2], w_neo[3], g_neo[3]);
        for (int i = 0; i < 16; i++) {
            out_ref[i] = base[i] + g_ref[0]*w_ref[0][i] + g_ref[1]*w_ref[1][i]
                                 + g_ref[2]*w_ref[2][i] + g_ref[3]*w_ref[3][i];
            double e = fabs((double)out_neo[i] - (double)out_ref[i]);
            if (e > max_fw_err) max_fw_err = e;
        }
        softmax16_probs_neon(out_neo, p, NULL);

        fw_update4_sgd_neon(g_neo, w_neo[0], w_neo[1], w_neo[2], w_neo[3],
                            p, y, lr_w, lr_g, 0.0f, 4.0f);
        for (int k = 0; k < 4; k++) {
            float dot = 0.0f;
            for (int i = 0; i < 16; i++) {
                float d = ((i == y) ? 1.0f : 0.0f) - p[i];
                dot += d * w_ref[k][i];
                w_ref[k][i] += lr_w[k] * d;
                double e = fabs((double)w_neo[k][i] - (double)w_ref[k][i]);
                if (e > max_fw_err) max_fw_err = e;
            }
            g_ref[k] += lr_g * dot;
            if (g_ref[k] < 0.0f) g_ref[k] = 0.0f;
            if (g_ref[k] > 4.0f) g_ref[k] = 4.0f;
            double ge = fabs((double)g_neo[k] - (double)g_ref[k]);
            if (ge > max_gate_err) max_gate_err = ge;
        }
    }

    int ok = (max_h_err < 1e-5) && (max_hi_err < 1e-5) && (max_lo_err < 1e-5) &&
             (max_fw_err < 1e-4) && (max_gate_err < 1e-4);
    printf("[VERIFY] Backbone max_err: h=%.3e hi=%.3e lo=%.3e | FW max_err: w=%.3e gate=%.3e | %s\n",
           max_h_err, max_hi_err, max_lo_err, max_fw_err, max_gate_err, ok ? "PASS" : "FAIL");
    return ok;
}

/* ------------------------------ Benchmark Harness ------------------------------ */
typedef enum {
    KERN_SCALAR_SOFTMAX,
    KERN_NEON_EXPF16,
    KERN_NEON_SOFTMAX,
    KERN_NEON_CONTEXT,
    KERN_NEON_HI_LOGITS,
    KERN_NEON_LO_LOGITS,
    KERN_SCALAR_BACKBONE_BYTE,
    KERN_NEON_BACKBONE_BYTE,
    KERN_NEON_FW_BYTE,
    KERN_NEON_HYBRID_BYTE
} KernelId;

typedef struct {
    KernelId id;
    const NeonModel *m;
    const uint8_t *data;
    size_t n_iters;
    uint64_t sink;
} BenchWorkerArg;

static void *bench_worker(void *arg) {
    BenchWorkerArg *a = (BenchWorkerArg *)arg;
    const NeonModel *m = a->m;
    const uint8_t *data = a->data;
    const size_t N = a->n_iters;
    uint64_t sink = 0;

    float z[16] __attribute__((aligned(16)));
    float h[32] __attribute__((aligned(16)));
    float lg[16] __attribute__((aligned(16)));
    float p[16] __attribute__((aligned(16)));
    uint32_t cum[17] __attribute__((aligned(16)));

    /* Fast-weight state (4 small 256-entry context tables per thread, L1-resident) */
    float fw0[64][16] __attribute__((aligned(64)));
    float fw1[64][16] __attribute__((aligned(64)));
    float fw2[64][16] __attribute__((aligned(64)));
    float fw3[64][16] __attribute__((aligned(64)));
    memset(fw0, 0, sizeof(fw0));
    memset(fw1, 0, sizeof(fw1));
    memset(fw2, 0, sizeof(fw2));
    memset(fw3, 0, sizeof(fw3));
    float gates[4] __attribute__((aligned(16))) = {0.35f, 0.30f, 0.25f, 0.20f};
    const float lr_w[4] = {0.15f, 0.12f, 0.08f, 0.05f};

    /* Seed initial vectors */
    for (int i = 0; i < 32; i++) h[i] = 0.1f * (float)(i - 16);
    for (int i = 0; i < 16; i++) lg[i] = 0.25f * (float)(i - 8);

    int p1 = 0, p2 = 0, p3 = 0, p4 = 0;

    switch (a->id) {
    case KERN_SCALAR_SOFTMAX:
        for (size_t t = 0; t < N; t++) {
            lg[t & 15] += 0.001f;
            softmax_quantize_ref(lg, cum);
            sink += cum[(t & 15) + 1];
        }
        break;

    case KERN_NEON_EXPF16:
        for (size_t t = 0; t < N; t++) {
            float32x4_t v0 = neon_expf4(vld1q_f32(lg + 0));
            float32x4_t v1 = neon_expf4(vld1q_f32(lg + 4));
            float32x4_t v2 = neon_expf4(vld1q_f32(lg + 8));
            float32x4_t v3 = neon_expf4(vld1q_f32(lg + 12));
            vst1q_f32(p + 0, v0); vst1q_f32(p + 4, v1);
            vst1q_f32(p + 8, v2); vst1q_f32(p + 12, v3);
            lg[t & 15] = (p[t & 15] > 1.0f) ? -1.0f : (lg[t & 15] + 0.01f);
            sink += (uint64_t)(p[t & 15] * 100.0f);
        }
        break;

    case KERN_NEON_SOFTMAX:
        for (size_t t = 0; t < N; t++) {
            lg[t & 15] += 0.001f;
            softmax_quantize_neon(lg, cum);
            sink += cum[(t & 15) + 1];
        }
        break;

    case KERN_NEON_CONTEXT:
        for (size_t t = 0; t < N; t++) {
            uint8_t b = data[t & 65535];
            model_context_neon(m, p1, p2, p3, p4, NULL, h);
            p4 = p3; p3 = p2; p2 = p1; p1 = b;
            sink += (uint64_t)(h[b & 31] * 1000.0f);
        }
        break;

    case KERN_NEON_HI_LOGITS:
        for (size_t t = 0; t < N; t++) {
            h[t & 31] += 0.0001f;
            model_hi_logits_neon(m, h, lg);
            sink += (uint64_t)(lg[t & 15] * 1000.0f);
        }
        break;

    case KERN_NEON_LO_LOGITS:
        for (size_t t = 0; t < N; t++) {
            int hi = data[t & 65535] >> 4;
            model_lo_logits_neon(m, h, hi, lg);
            sink += (uint64_t)(lg[hi] * 1000.0f);
        }
        break;

    case KERN_SCALAR_BACKBONE_BYTE:
        for (size_t t = 0; t < N; t++) {
            uint8_t b = data[t & 65535];
            int hi = b >> 4, lo = b & 15;
            model_context_ref(m, p1, p2, p3, p4, z, h);
            model_hi_logits_ref(m, h, lg);
            softmax_quantize_ref(lg, cum);
            sink += cum[hi + 1] - cum[hi];
            model_lo_logits_ref(m, h, hi, lg);
            softmax_quantize_ref(lg, cum);
            sink += cum[lo + 1] - cum[lo];
            p4 = p3; p3 = p2; p2 = p1; p1 = b;
        }
        break;

    case KERN_NEON_BACKBONE_BYTE:
        for (size_t t = 0; t < N; t++) {
            uint8_t b = data[t & 65535];
            int hi = b >> 4, lo = b & 15;
            model_context_neon(m, p1, p2, p3, p4, NULL, h);
            model_hi_logits_neon(m, h, lg);
            softmax_quantize_neon(lg, cum);
            sink += cum[hi + 1] - cum[hi];
            model_lo_logits_neon(m, h, hi, lg);
            softmax_quantize_neon(lg, cum);
            sink += cum[lo + 1] - cum[lo];
            p4 = p3; p3 = p2; p2 = p1; p1 = b;
        }
        break;

    case KERN_NEON_FW_BYTE:
        /* 2 nibbles per byte: mix4 + softmax_q_probs + update4_sgd */
        for (size_t t = 0; t < N; t++) {
            uint8_t b = data[t & 65535];
            int hi = b >> 4, lo = b & 15;
            int c0 = p1 & 63, c1 = (p1 ^ (p2 << 1)) & 63;
            int c2 = (p2 ^ p3) & 63, c3 = (p3 ^ p4) & 63;

            fw_logit_mix4_neon(lg, lg, 0.5f,
                               fw0[c0], gates[0], fw1[c1], gates[1],
                               fw2[c2], gates[2], fw3[c3], gates[3]);
            softmax_quantize_probs_neon(lg, cum, p);
            sink += cum[hi + 1] - cum[hi];
            fw_update4_sgd_neon(gates, fw0[c0], fw1[c1], fw2[c2], fw3[c3],
                                p, hi, lr_w, 0.01f, 0.0f, 4.0f);

            int d0 = (c0 ^ hi) & 63, d1 = (c1 ^ hi) & 63;
            int d2 = (c2 ^ hi) & 63, d3 = (c3 ^ hi) & 63;
            fw_logit_mix4_neon(lg, lg, 0.5f,
                               fw0[d0], gates[0], fw1[d1], gates[1],
                               fw2[d2], gates[2], fw3[d3], gates[3]);
            softmax_quantize_probs_neon(lg, cum, p);
            sink += cum[lo + 1] - cum[lo];
            fw_update4_sgd_neon(gates, fw0[d0], fw1[d1], fw2[d2], fw3[d3],
                                p, lo, lr_w, 0.01f, 0.0f, 4.0f);
            p4 = p3; p3 = p2; p2 = p1; p1 = b;
        }
        break;

    case KERN_NEON_HYBRID_BYTE:
        /* Full NeonBackbone + 4-table Fast-Weight Neural Layer + 2x softmax_q per byte */
        for (size_t t = 0; t < N; t++) {
            uint8_t b = data[t & 65535];
            int hi = b >> 4, lo = b & 15;
            int c0 = p1 & 63, c1 = (p1 ^ (p2 << 1)) & 63;
            int c2 = (p2 ^ p3) & 63, c3 = (p3 ^ p4) & 63;

            model_context_neon(m, p1, p2, p3, p4, NULL, h);

            float base_lg[16] __attribute__((aligned(16)));
            model_hi_logits_neon(m, h, base_lg);
            fw_logit_mix4_neon(lg, base_lg, 1.0f,
                               fw0[c0], gates[0], fw1[c1], gates[1],
                               fw2[c2], gates[2], fw3[c3], gates[3]);
            softmax_quantize_probs_neon(lg, cum, p);
            sink += cum[hi + 1] - cum[hi];
            fw_update4_sgd_neon(gates, fw0[c0], fw1[c1], fw2[c2], fw3[c3],
                                p, hi, lr_w, 0.01f, 0.0f, 4.0f);

            int d0 = (c0 ^ hi) & 63, d1 = (c1 ^ hi) & 63;
            int d2 = (c2 ^ hi) & 63, d3 = (c3 ^ hi) & 63;
            model_lo_logits_neon(m, h, hi, base_lg);
            fw_logit_mix4_neon(lg, base_lg, 1.0f,
                               fw0[d0], gates[0], fw1[d1], gates[1],
                               fw2[d2], gates[2], fw3[d3], gates[3]);
            softmax_quantize_probs_neon(lg, cum, p);
            sink += cum[lo + 1] - cum[lo];
            fw_update4_sgd_neon(gates, fw0[d0], fw1[d1], fw2[d2], fw3[d3],
                                p, lo, lr_w, 0.01f, 0.0f, 4.0f);

            p4 = p3; p3 = p2; p2 = p1; p1 = b;
        }
        break;
    }

    a->sink = sink;
    return NULL;
}

static void run_bench(const char *name, KernelId id, const NeonModel *m,
                      const uint8_t *data, size_t n_iters, int n_threads) {
    /* 1-core */
    BenchWorkerArg arg1 = { id, m, data, n_iters, 0 };
    double t0 = now_sec();
    bench_worker(&arg1);
    double dt1 = now_sec() - t0;
    double ns1 = (dt1 * 1e9) / (double)n_iters;
    double mb1 = ((double)n_iters / 1e6) / dt1;

    /* N-core (12-core) */
    pthread_t *tids = malloc((size_t)n_threads * sizeof(pthread_t));
    BenchWorkerArg *args = malloc((size_t)n_threads * sizeof(BenchWorkerArg));
    for (int i = 0; i < n_threads; i++) {
        args[i].id = id; args[i].m = m; args[i].data = data;
        args[i].n_iters = n_iters; args[i].sink = 0;
    }
    double t1 = now_sec();
    for (int i = 0; i < n_threads; i++) pthread_create(&tids[i], NULL, bench_worker, &args[i]);
    uint64_t sinkN = 0;
    for (int i = 0; i < n_threads; i++) { pthread_join(tids[i], NULL); sinkN += args[i].sink; }
    double dtN = now_sec() - t1;
    double total_ops = (double)n_iters * (double)n_threads;
    double nsN = (dtN * 1e9) / total_ops;
    double mbN = (total_ops / 1e6) / dtN;

    printf("%-30s | %7.2f ns/op (%7.2f MB/s) | %2d-core: %6.2f ns/op (%8.2f MB/s) [sink=%llu]\n",
           name, ns1, mb1, n_threads, nsN, mbN,
           (unsigned long long)((arg1.sink ^ sinkN) & 0xFFFFu));

    free(tids);
    free(args);
}

int main(int argc, char **argv) {
    const char *model_path = (argc > 1) ? argv[1] : "/Users/wsb/lp-gz/models/neon_slm.bin";
    NeonModel m;
    if (load_neon_model(model_path, &m)) {
        printf("Loaded NSLM0001 model from %s\n", model_path);
    } else {
        printf("Model %s not found; using deterministic random weights\n", model_path);
        init_random_model(&m);
    }

    int ok = 1;
    ok &= verify_expf_and_silu();
    ok &= verify_softmax_quantize(&m);
    ok &= verify_backbone_and_fw(&m);
    if (!ok) {
        fprintf(stderr, "VERIFICATION FAILED!\n");
        free_neon_model(&m);
        return 1;
    }

    /* Prepare 64KB synthetic realistic byte stream */
    uint8_t *data = malloc(65536);
    for (int i = 0; i < 65536; i++) data[i] = (uint8_t)(xorshift32() & 0xFF);

    long n_cores = sysconf(_SC_NPROCESSORS_ONLN);
    int nt = (n_cores > 0) ? (int)n_cores : 12;
    printf("\n=== ARM64 NEON Microbenchmarks (detected %d cores) ===\n", nt);
    printf("%-30s | %-28s | %-34s\n", "Kernel", "1-Core", "Multi-Core");
    printf("-----------------------------------------------------------------------------------------------------\n");

    const size_t N_MICRO = 2000000;
    const size_t N_BYTE  = 1000000;

    run_bench("scalar softmax_quantize (1x)", KERN_SCALAR_SOFTMAX,       &m, data, N_MICRO, nt);
    run_bench("neon_expf4 x4 (16 floats)",    KERN_NEON_EXPF16,          &m, data, N_MICRO, nt);
    run_bench("neon softmax_quantize (1x)",   KERN_NEON_SOFTMAX,         &m, data, N_MICRO, nt);
    run_bench("neon model_context",           KERN_NEON_CONTEXT,         &m, data, N_MICRO, nt);
    run_bench("neon model_hi_logits",         KERN_NEON_HI_LOGITS,       &m, data, N_MICRO, nt);
    run_bench("neon model_lo_logits",         KERN_NEON_LO_LOGITS,       &m, data, N_MICRO, nt);
    printf("-----------------------------------------------------------------------------------------------------\n");
    run_bench("scalar NeonBackbone /byte",    KERN_SCALAR_BACKBONE_BYTE, &m, data, N_BYTE / 2, nt);
    run_bench("neon   NeonBackbone /byte",    KERN_NEON_BACKBONE_BYTE,   &m, data, N_BYTE, nt);
    run_bench("neon   FastWeight4  /byte",    KERN_NEON_FW_BYTE,         &m, data, N_BYTE, nt);
    run_bench("neon   Hybrid Full  /byte",    KERN_NEON_HYBRID_BYTE,     &m, data, N_BYTE, nt);

    free(data);
    free_neon_model(&m);
    return 0;
}
