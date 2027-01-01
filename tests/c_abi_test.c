/*
 * c_abi_test.c — C99 drop-in libzstd ABI compatibility test for liblpgz.
 *
 * Exercises:
 *   - ZSTD_compressBound
 *   - ZSTD_compress / ZSTD_decompress
 *   - ZSTD_getFrameContentSize
 *   - ZSTD_isError
 *   - ZSTD_createCCtx / ZSTD_compressCCtx / ZSTD_freeCCtx
 *   - ZSTD_createDCtx / ZSTD_decompressDCtx / ZSTD_freeDCtx
 *
 * Payloads:
 *   - Empty (0 bytes)
 *   - Small (1 byte, 13 bytes, 64 bytes)
 *   - Repetitive (16 KiB structured text)
 *   - Binary (64 KiB pseudo-random + all 256 byte values, 300 KiB multi-block)
 *   - Error-handling paths (undersized dst, corrupt frame)
 */

#include "lpgz_zstd.h"

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_failures++;                                                      \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static void fill_repetitive(uint8_t *buf, size_t len) {
    static const char pattern[] =
        "{\"service\":\"lpgz\",\"codec\":\"neural-range\",\"status\":\"ok\","
        "\"msg\":\"The quick brown fox jumps over the lazy dog 0123456789\"}\n";
    const size_t pat_len = sizeof(pattern) - 1;
    for (size_t i = 0; i < len; i++) {
        buf[i] = (uint8_t)pattern[i % pat_len];
    }
}

static void fill_binary(uint8_t *buf, size_t len, uint32_t seed) {
    /* Deterministic xorshift32 mixed with all 256 byte values up front. */
    uint32_t x = seed ? seed : 0x12345678u;
    for (size_t i = 0; i < len; i++) {
        if (i < 256) {
            buf[i] = (uint8_t)i;
        } else {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            buf[i] = (uint8_t)(x & 0xFFu);
        }
    }
}

static int verify_oneshot(const char *label, const uint8_t *src, size_t src_size, int level) {
    size_t bound = ZSTD_compressBound(src_size);
    CHECK(bound > 0, "%s: ZSTD_compressBound(%llu) returned 0",
          label, (unsigned long long)src_size);

    uint8_t *compressed = (uint8_t *)malloc(bound);
    CHECK(compressed != NULL, "%s: malloc(%llu) failed",
          label, (unsigned long long)bound);

    size_t c_size = ZSTD_compress(compressed, bound, src, src_size, level);
    if (ZSTD_isError(c_size)) {
        free(compressed);
        CHECK(0, "%s (level %d): ZSTD_compress returned error (%llu)",
              label, level, (unsigned long long)c_size);
    }
    CHECK(c_size > 0 && c_size <= bound,
          "%s (level %d): unexpected compressed size %llu (bound %llu)",
          label, level, (unsigned long long)c_size, (unsigned long long)bound);

    unsigned long long fcs = ZSTD_getFrameContentSize(compressed, c_size);
    if (fcs != (unsigned long long)src_size) {
        free(compressed);
        CHECK(0, "%s (level %d): ZSTD_getFrameContentSize=%llu, expected %llu",
              label, level, fcs, (unsigned long long)src_size);
    }

    size_t dst_cap = src_size > 0 ? src_size : 1;
    uint8_t *decompressed = (uint8_t *)malloc(dst_cap);
    if (decompressed == NULL) {
        free(compressed);
        CHECK(0, "%s: malloc(%llu) for decompression failed",
              label, (unsigned long long)dst_cap);
    }
    memset(decompressed, 0xA5, dst_cap);

    size_t d_size = ZSTD_decompress(decompressed, src_size, compressed, c_size);
    if (ZSTD_isError(d_size)) {
        free(decompressed);
        free(compressed);
        CHECK(0, "%s (level %d): ZSTD_decompress returned error (%llu)",
              label, level, (unsigned long long)d_size);
    }
    if (d_size != src_size) {
        free(decompressed);
        free(compressed);
        CHECK(0, "%s (level %d): decompressed size %llu != expected %llu",
              label, level, (unsigned long long)d_size, (unsigned long long)src_size);
    }
    if (src_size > 0 && memcmp(src, decompressed, src_size) != 0) {
        free(decompressed);
        free(compressed);
        CHECK(0, "%s (level %d): bit-exact mismatch after one-shot round-trip",
              label, level);
    }

    free(decompressed);
    free(compressed);
    printf("  [PASS] oneshot  %-20s level=%-2d  %7llu -> %7llu bytes\n",
           label, level, (unsigned long long)src_size, (unsigned long long)c_size);
    return 0;
}

static int verify_ctx(ZSTD_CCtx *cctx, ZSTD_DCtx *dctx,
                      const char *label, const uint8_t *src, size_t src_size, int level) {
    size_t bound = ZSTD_compressBound(src_size);
    CHECK(bound > 0, "%s (ctx): ZSTD_compressBound(%llu) returned 0",
          label, (unsigned long long)src_size);

    uint8_t *compressed = (uint8_t *)malloc(bound);
    CHECK(compressed != NULL, "%s (ctx): malloc(%llu) failed",
          label, (unsigned long long)bound);

    size_t c_size = ZSTD_compressCCtx(cctx, compressed, bound, src, src_size, level);
    if (ZSTD_isError(c_size)) {
        free(compressed);
        CHECK(0, "%s (ctx, level %d): ZSTD_compressCCtx returned error (%llu)",
              label, level, (unsigned long long)c_size);
    }

    unsigned long long fcs = ZSTD_getFrameContentSize(compressed, c_size);
    if (fcs != (unsigned long long)src_size) {
        free(compressed);
        CHECK(0, "%s (ctx, level %d): ZSTD_getFrameContentSize=%llu, expected %llu",
              label, level, fcs, (unsigned long long)src_size);
    }

    size_t dst_cap = src_size > 0 ? src_size : 1;
    uint8_t *decompressed = (uint8_t *)malloc(dst_cap);
    if (decompressed == NULL) {
        free(compressed);
        CHECK(0, "%s (ctx): malloc(%llu) for decompression failed",
              label, (unsigned long long)dst_cap);
    }
    memset(decompressed, 0x5A, dst_cap);

    size_t d_size = ZSTD_decompressDCtx(dctx, decompressed, src_size, compressed, c_size);
    if (ZSTD_isError(d_size)) {
        free(decompressed);
        free(compressed);
        CHECK(0, "%s (ctx, level %d): ZSTD_decompressDCtx returned error (%llu)",
              label, level, (unsigned long long)d_size);
    }
    if (d_size != src_size) {
        free(decompressed);
        free(compressed);
        CHECK(0, "%s (ctx, level %d): decompressed size %llu != expected %llu",
              label, level, (unsigned long long)d_size, (unsigned long long)src_size);
    }
    if (src_size > 0 && memcmp(src, decompressed, src_size) != 0) {
        free(decompressed);
        free(compressed);
        CHECK(0, "%s (ctx, level %d): bit-exact mismatch after CCtx/DCtx round-trip",
              label, level);
    }

    free(decompressed);
    free(compressed);
    printf("  [PASS] cctx/dctx %-19s level=%-2d  %7llu -> %7llu bytes\n",
           label, level, (unsigned long long)src_size, (unsigned long long)c_size);
    return 0;
}

static int verify_error_paths(void) {
    const uint8_t sample[] = "lpgz C ABI error-handling verification payload";
    const size_t sample_len = sizeof(sample) - 1;

    /* 1. Compress into 0-byte dstCapacity must report error. */
    uint8_t tiny[4] = {0};
    size_t rc = ZSTD_compress(tiny, 0, sample, sample_len, 3);
    CHECK(ZSTD_isError(rc) != 0,
          "ZSTD_compress with dstCapacity=0 should fail, got %llu",
          (unsigned long long)rc);

    /* 2. Decompress corrupted/invalid frame must report error. */
    const uint8_t garbage[32] = {
        0xDE, 0xAD, 0xBE, 0xEF, 0x00, 0x01, 0x02, 0x03,
        0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80
    };
    uint8_t out[64] = {0};
    rc = ZSTD_decompress(out, sizeof(out), garbage, sizeof(garbage));
    CHECK(ZSTD_isError(rc) != 0,
          "ZSTD_decompress on garbage input should fail, got %llu",
          (unsigned long long)rc);

    /* 3. Decompress valid frame into undersized destination must report error. */
    size_t bound = ZSTD_compressBound(sample_len);
    uint8_t *comp = (uint8_t *)malloc(bound);
    CHECK(comp != NULL, "malloc(%llu) failed", (unsigned long long)bound);

    size_t c_size = ZSTD_compress(comp, bound, sample, sample_len, 3);
    if (ZSTD_isError(c_size)) {
        free(comp);
        CHECK(0, "setup ZSTD_compress failed (%llu)", (unsigned long long)c_size);
    }

    rc = ZSTD_decompress(out, sample_len - 1, comp, c_size);
    free(comp);
    CHECK(ZSTD_isError(rc) != 0,
          "ZSTD_decompress with undersized dstCapacity should fail, got %llu",
          (unsigned long long)rc);

    /* 4. Non-error size values must return 0 from ZSTD_isError. */
    CHECK(ZSTD_isError(0) == 0, "ZSTD_isError(0) must be 0");
    CHECK(ZSTD_isError(1024) == 0, "ZSTD_isError(1024) must be 0");

    printf("  [PASS] error-paths (dstTooSmall, corruptFrame, ZSTD_isError)\n");
    return 0;
}

int main(void) {
    printf("=== lpgz C99 libzstd ABI test suite ===\n");

    /* Payloads */
    uint8_t empty_dummy[1] = {0};
    uint8_t one_byte[1] = {0x42};
    const uint8_t small_str[] = "Hello, lpgz!";
    uint8_t small_64[64];
    for (size_t i = 0; i < sizeof(small_64); i++) {
        small_64[i] = (uint8_t)((i * 7u + 3u) & 0xFFu);
    }

    const size_t rep_size = 16 * 1024;
    uint8_t *rep_buf = (uint8_t *)malloc(rep_size);
    if (!rep_buf) {
        fprintf(stderr, "OOM allocating repetitive payload\n");
        return 1;
    }
    fill_repetitive(rep_buf, rep_size);

    const size_t bin_size = 64 * 1024;
    uint8_t *bin_buf = (uint8_t *)malloc(bin_size);
    if (!bin_buf) {
        free(rep_buf);
        fprintf(stderr, "OOM allocating binary payload\n");
        return 1;
    }
    fill_binary(bin_buf, bin_size, 0xC0FFEE11u);

    const size_t multi_size = 300 * 1024; /* > 256 KiB single block */
    uint8_t *multi_buf = (uint8_t *)malloc(multi_size);
    if (!multi_buf) {
        free(bin_buf);
        free(rep_buf);
        fprintf(stderr, "OOM allocating multi-block payload\n");
        return 1;
    }
    fill_repetitive(multi_buf, multi_size / 2);
    fill_binary(multi_buf + multi_size / 2, multi_size - multi_size / 2, 0xBEEF4242u);

    /* One-shot API tests across payloads and compression levels */
    verify_oneshot("empty-0B",       empty_dummy, 0,                    3);
    verify_oneshot("small-1B",       one_byte,    sizeof(one_byte),     3);
    verify_oneshot("small-12B",      small_str,   sizeof(small_str)-1,  1);
    verify_oneshot("small-64B",      small_64,    sizeof(small_64),     3);
    verify_oneshot("repetitive-16K", rep_buf,     rep_size,             3);
    verify_oneshot("repetitive-16K", rep_buf,     rep_size,             9);
    verify_oneshot("binary-64K",     bin_buf,     bin_size,             3);
    verify_oneshot("multiblock-300K",multi_buf,   multi_size,           3);

    /* Reusable CCtx / DCtx API tests */
    ZSTD_CCtx *cctx = ZSTD_createCCtx();
    ZSTD_DCtx *dctx = ZSTD_createDCtx();
    if (!cctx || !dctx) {
        fprintf(stderr, "FAIL: ZSTD_createCCtx / ZSTD_createDCtx returned NULL\n");
        g_failures++;
    } else {
        verify_ctx(cctx, dctx, "empty-0B",        empty_dummy, 0,                   3);
        verify_ctx(cctx, dctx, "small-1B",        one_byte,    sizeof(one_byte),    1);
        verify_ctx(cctx, dctx, "small-12B",       small_str,   sizeof(small_str)-1, 3);
        verify_ctx(cctx, dctx, "repetitive-16K",  rep_buf,     rep_size,            3);
        verify_ctx(cctx, dctx, "binary-64K",      bin_buf,     bin_size,            6);
        verify_ctx(cctx, dctx, "multiblock-300K", multi_buf,   multi_size,          3);

        size_t free_c = ZSTD_freeCCtx(cctx);
        size_t free_d = ZSTD_freeDCtx(dctx);
        if (ZSTD_isError(free_c) || ZSTD_isError(free_d)) {
            fprintf(stderr, "FAIL: ZSTD_freeCCtx / ZSTD_freeDCtx returned error\n");
            g_failures++;
        }
    }

    /* Error-handling tests */
    verify_error_paths();

    free(multi_buf);
    free(bin_buf);
    free(rep_buf);

    if (g_failures > 0) {
        fprintf(stderr, "=== FAILED (%d failure(s)) ===\n", g_failures);
        return 1;
    }

    printf("=== ALL C ABI TESTS PASSED ===\n");
    return 0;
}
