/*
 * lpgz_zstd.h — Drop-in C99/C++ header for liblpgz (LPGZ_* and ZSTD_* C ABI).
 *
 * Any C/C++ program using <zstd.h> can swap in `#include "lpgz_zstd.h"` and
 * link with `-llpgz` (built with the `zstd-symbols` feature for `ZSTD_*`).
 */

#ifndef LPGZ_ZSTD_H
#define LPGZ_ZSTD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * Constants
 * ------------------------------------------------------------------------- */

#define LPGZ_VERSION_MAJOR    1
#define LPGZ_VERSION_MINOR    5
#define LPGZ_VERSION_RELEASE  6
#define LPGZ_VERSION_NUMBER   (LPGZ_VERSION_MAJOR * 100 * 100 + LPGZ_VERSION_MINOR * 100 + LPGZ_VERSION_RELEASE)

#define LPGZ_CLEVEL_DEFAULT   3

#define LPGZ_CONTENTSIZE_UNKNOWN ((unsigned long long)(0ULL - 1))
#define LPGZ_CONTENTSIZE_ERROR   ((unsigned long long)(0ULL - 2))

#ifndef ZSTD_CLEVEL_DEFAULT
#define ZSTD_CLEVEL_DEFAULT      LPGZ_CLEVEL_DEFAULT
#endif

#ifndef ZSTD_CONTENTSIZE_UNKNOWN
#define ZSTD_CONTENTSIZE_UNKNOWN LPGZ_CONTENTSIZE_UNKNOWN
#endif

#ifndef ZSTD_CONTENTSIZE_ERROR
#define ZSTD_CONTENTSIZE_ERROR   LPGZ_CONTENTSIZE_ERROR
#endif

/* -------------------------------------------------------------------------
 * Opaque Context Types
 * ------------------------------------------------------------------------- */

typedef struct LpgzCCtx LpgzCCtx;
typedef struct LpgzDCtx LpgzDCtx;

typedef LpgzCCtx ZSTD_CCtx;
typedef LpgzDCtx ZSTD_DCtx;

/* -------------------------------------------------------------------------
 * LPGZ_* Native C ABI (always exported by liblpgz)
 * ------------------------------------------------------------------------- */

uint32_t    LPGZ_versionNumber(void);
const char *LPGZ_versionString(void);

size_t      LPGZ_compress(void *dst, size_t dstCapacity,
                          const void *src, size_t srcSize,
                          int compressionLevel);

size_t      LPGZ_decompress(void *dst, size_t dstCapacity,
                            const void *src, size_t compressedSize);

size_t      LPGZ_compressBound(size_t srcSize);

unsigned long long LPGZ_getFrameContentSize(const void *src, size_t srcSize);

unsigned    LPGZ_isError(size_t code);
const char *LPGZ_getErrorName(size_t code);

LpgzCCtx   *LPGZ_createCCtx(void);
LpgzCCtx   *LPGZ_createCCtxWithModel(const char *modelPath);
LpgzCCtx   *LPGZ_createCCtxWithModelBytes(const void *modelData, size_t modelSize);
uint32_t    LPGZ_getCCtxModelId(const LpgzCCtx *cctx);
size_t      LPGZ_freeCCtx(LpgzCCtx *cctx);
size_t      LPGZ_compressCCtx(LpgzCCtx *cctx,
                              void *dst, size_t dstCapacity,
                              const void *src, size_t srcSize,
                              int compressionLevel);

LpgzDCtx   *LPGZ_createDCtx(void);
LpgzDCtx   *LPGZ_createDCtxWithModel(const char *modelPath);
LpgzDCtx   *LPGZ_createDCtxWithModelBytes(const void *modelData, size_t modelSize);
uint32_t    LPGZ_getDCtxModelId(const LpgzDCtx *dctx);
size_t      LPGZ_freeDCtx(LpgzDCtx *dctx);
size_t      LPGZ_decompressDCtx(LpgzDCtx *dctx,
                                void *dst, size_t dstCapacity,
                                const void *src, size_t srcSize);

/* -------------------------------------------------------------------------
 * ZSTD_* Drop-In C ABI (exported when liblpgz is built with `zstd-symbols`)
 * ------------------------------------------------------------------------- */

uint32_t    ZSTD_versionNumber(void);
const char *ZSTD_versionString(void);

size_t      ZSTD_compress(void *dst, size_t dstCapacity,
                          const void *src, size_t srcSize,
                          int compressionLevel);

size_t      ZSTD_decompress(void *dst, size_t dstCapacity,
                            const void *src, size_t compressedSize);

size_t      ZSTD_compressBound(size_t srcSize);

unsigned long long ZSTD_getFrameContentSize(const void *src, size_t srcSize);

unsigned    ZSTD_isError(size_t code);
const char *ZSTD_getErrorName(size_t code);

ZSTD_CCtx  *ZSTD_createCCtx(void);
size_t      ZSTD_freeCCtx(ZSTD_CCtx *cctx);
size_t      ZSTD_compressCCtx(ZSTD_CCtx *cctx,
                              void *dst, size_t dstCapacity,
                              const void *src, size_t srcSize,
                              int compressionLevel);

ZSTD_DCtx  *ZSTD_createDCtx(void);
size_t      ZSTD_freeDCtx(ZSTD_DCtx *dctx);
size_t      ZSTD_decompressDCtx(ZSTD_DCtx *dctx,
                                void *dst, size_t dstCapacity,
                                const void *src, size_t srcSize);

#ifdef __cplusplus
}
#endif

#endif /* LPGZ_ZSTD_H */
