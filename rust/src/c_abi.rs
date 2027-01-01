//! Drop-in C ABI replacement for `libzstd`.
//!
//! Always exports `LPGZ_*` symbols. When compiled with `--features zstd-symbols`,
//! also exports the exact `ZSTD_*` symbols for drop-in linking (`-llpgz`).

use std::ffi::{c_char, c_int, c_void, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::slice;

use crate::engine::{self, CompressOptions, WorkerContext};
use crate::model::Model;

/// Version number in libzstd format: `MAJOR * 10000 + MINOR * 100 + RELEASE`.
pub const LPGZ_VERSION_NUMBER: u32 = 10506;
const LPGZ_VERSION_STRING: &[u8] = b"1.5.6-lpgz\0";

/// Sentinel returned by `*_getFrameContentSize` when size is unknown.
pub const LPGZ_CONTENTSIZE_UNKNOWN: u64 = u64::MAX;
/// Sentinel returned by `*_getFrameContentSize` when the header is invalid.
pub const LPGZ_CONTENTSIZE_ERROR: u64 = u64::MAX - 1;

pub const ZSTD_CONTENTSIZE_UNKNOWN: u64 = LPGZ_CONTENTSIZE_UNKNOWN;
pub const ZSTD_CONTENTSIZE_ERROR: u64 = LPGZ_CONTENTSIZE_ERROR;

// Error encoding matching libzstd: high-range `size_t` values `usize::MAX - code + 1`.
const ERR_MAX_CODE: usize = 1024;
const ERR_GENERIC: usize = 1;
const ERR_PREFIX_UNKNOWN: usize = 10;
const ERR_CORRUPTION_DETECTED: usize = 20;
const ERR_DST_SIZE_TOO_SMALL: usize = 70;
const ERR_SRC_SIZE_WRONG: usize = 72;
const ERR_NULL_POINTER: usize = 100;

#[inline]
fn encode_error(code: usize) -> usize {
    debug_assert!((1..=ERR_MAX_CODE).contains(&code));
    usize::MAX - code + 1
}

#[inline]
fn is_error_code(code: usize) -> bool {
    code > usize::MAX - ERR_MAX_CODE
}

#[inline]
fn decode_error(code: usize) -> usize {
    if is_error_code(code) {
        usize::MAX - code + 1
    } else {
        0
    }
}

enum ModelRef {
    Static(&'static Model),
    Owned(Box<Model>),
}

impl ModelRef {
    #[inline]
    fn as_ref(&self) -> &Model {
        match self {
            ModelRef::Static(m) => m,
            ModelRef::Owned(m) => m,
        }
    }
}

unsafe fn load_model_from_cpath(model_path: *const c_char) -> Result<ModelRef, ()> {
    if model_path.is_null() {
        return Ok(ModelRef::Static(Model::default_embedded()));
    }
    let Ok(s) = CStr::from_ptr(model_path).to_str() else {
        return Err(());
    };
    if s.is_empty() {
        return Ok(ModelRef::Static(Model::default_embedded()));
    }
    Model::load_file(Path::new(s))
        .map(|m| ModelRef::Owned(Box::new(m)))
        .map_err(|_| ())
}

unsafe fn load_model_from_bytes(model_data: *const c_void, model_size: usize) -> Result<ModelRef, ()> {
    if model_data.is_null() || model_size == 0 {
        return Err(());
    }
    let buf = slice::from_raw_parts(model_data as *const u8, model_size);
    Model::from_bytes(buf)
        .map(|m| ModelRef::Owned(Box::new(m)))
        .map_err(|_| ())
}

/// Opaque compression context (`LpgzCCtx` / `ZSTD_CCtx`).
pub struct LpgzCCtx {
    model: ModelRef,
    ctx: WorkerContext,
    opts: CompressOptions,
}

/// Opaque decompression context (`LpgzDCtx` / `ZSTD_DCtx`).
pub struct LpgzDCtx {
    model: ModelRef,
    ctx: WorkerContext,
}

unsafe fn input_slice<'a>(ptr: *const c_void, len: usize) -> Result<&'a [u8], usize> {
    if len == 0 {
        return Ok(&[]);
    }
    if ptr.is_null() {
        return Err(encode_error(ERR_NULL_POINTER));
    }
    Ok(slice::from_raw_parts(ptr as *const u8, len))
}

unsafe fn write_output(dst: *mut c_void, dst_capacity: usize, data: &[u8]) -> usize {
    if data.len() > dst_capacity {
        return encode_error(ERR_DST_SIZE_TOO_SMALL);
    }
    if data.is_empty() {
        return 0;
    }
    if dst.is_null() {
        return encode_error(ERR_NULL_POINTER);
    }
    let out = slice::from_raw_parts_mut(dst as *mut u8, data.len());
    out.copy_from_slice(data);
    data.len()
}

fn classify_decompress_error(msg: &str) -> usize {
    let lower = msg.to_ascii_lowercase();
    if lower.contains("magic") || lower.contains("prefix") || lower.contains("header") {
        encode_error(ERR_PREFIX_UNKNOWN)
    } else if lower.contains("truncat") || lower.contains("short") || lower.contains("size") {
        encode_error(ERR_SRC_SIZE_WRONG)
    } else if lower.contains("corrupt") || lower.contains("crc") || lower.contains("invalid") {
        encode_error(ERR_CORRUPTION_DETECTED)
    } else {
        encode_error(ERR_GENERIC)
    }
}

// ---------------------------------------------------------------------------
// Always-exported LPGZ_* C ABI
// ---------------------------------------------------------------------------

#[no_mangle]
pub unsafe extern "C" fn LPGZ_versionNumber() -> u32 {
    LPGZ_VERSION_NUMBER
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_versionString() -> *const c_char {
    LPGZ_VERSION_STRING.as_ptr() as *const c_char
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_compressBound(src_size: usize) -> usize {
    engine::compress_bound(src_size)
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_isError(code: usize) -> u32 {
    if is_error_code(code) {
        1
    } else {
        0
    }
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_getErrorName(code: usize) -> *const c_char {
    let msg: &'static [u8] = match decode_error(code) {
        0 => b"No error detected\0",
        ERR_GENERIC => b"Error (generic)\0",
        ERR_PREFIX_UNKNOWN => b"Unknown frame descriptor\0",
        ERR_CORRUPTION_DETECTED => b"Data corruption detected\0",
        ERR_DST_SIZE_TOO_SMALL => b"Destination buffer is too small\0",
        ERR_SRC_SIZE_WRONG => b"Src size is incorrect\0",
        ERR_NULL_POINTER => b"Null pointer argument\0",
        _ => b"Unspecified error code\0",
    };
    msg.as_ptr() as *const c_char
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_getFrameContentSize(src: *const c_void, src_size: usize) -> u64 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Ok(input) = input_slice(src, src_size) else {
            return LPGZ_CONTENTSIZE_ERROR;
        };
        if input.is_empty() {
            return LPGZ_CONTENTSIZE_ERROR;
        }
        match engine::frame_content_size(input) {
            Some(sz) => sz,
            None => LPGZ_CONTENTSIZE_ERROR,
        }
    }));
    res.unwrap_or(LPGZ_CONTENTSIZE_ERROR)
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_compress(
    dst: *mut c_void,
    dst_capacity: usize,
    src: *const c_void,
    src_size: usize,
    compression_level: c_int,
) -> usize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let input = match input_slice(src, src_size) {
            Ok(s) => s,
            Err(e) => return e,
        };
        let opts = CompressOptions {
            level: compression_level,
            ..CompressOptions::default()
        };
        match engine::compress_frame(Model::default_embedded(), input, &opts) {
            Ok(compressed) => write_output(dst, dst_capacity, &compressed),
            Err(_) => encode_error(ERR_GENERIC),
        }
    }));
    res.unwrap_or_else(|_| encode_error(ERR_GENERIC))
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_decompress(
    dst: *mut c_void,
    dst_capacity: usize,
    src: *const c_void,
    compressed_size: usize,
) -> usize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let input = match input_slice(src, compressed_size) {
            Ok(s) => s,
            Err(e) => return e,
        };
        if let Some(expected) = engine::frame_content_size(input) {
            if expected > dst_capacity as u64 {
                return encode_error(ERR_DST_SIZE_TOO_SMALL);
            }
        }
        match engine::decompress_frame(Model::default_embedded(), input) {
            Ok(decoded) => write_output(dst, dst_capacity, &decoded),
            Err(msg) => classify_decompress_error(&msg),
        }
    }));
    res.unwrap_or_else(|_| encode_error(ERR_GENERIC))
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_createCCtx() -> *mut LpgzCCtx {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let cctx = Box::new(LpgzCCtx {
            model: ModelRef::Static(Model::default_embedded()),
            ctx: WorkerContext::new(),
            opts: CompressOptions::default(),
        });
        Box::into_raw(cctx)
    }));
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_createCCtxWithModel(model_path: *const c_char) -> *mut LpgzCCtx {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Ok(model) = load_model_from_cpath(model_path) else {
            return std::ptr::null_mut();
        };
        let cctx = Box::new(LpgzCCtx {
            model,
            ctx: WorkerContext::new(),
            opts: CompressOptions::default(),
        });
        Box::into_raw(cctx)
    }));
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_createCCtxWithModelBytes(
    model_data: *const c_void,
    model_size: usize,
) -> *mut LpgzCCtx {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Ok(model) = load_model_from_bytes(model_data, model_size) else {
            return std::ptr::null_mut();
        };
        let cctx = Box::new(LpgzCCtx {
            model,
            ctx: WorkerContext::new(),
            opts: CompressOptions::default(),
        });
        Box::into_raw(cctx)
    }));
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_getCCtxModelId(cctx: *const LpgzCCtx) -> u32 {
    if cctx.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| (*cctx).model.as_ref().model_id())).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_freeCCtx(cctx: *mut LpgzCCtx) -> usize {
    if !cctx.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(cctx));
        }));
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_compressCCtx(
    cctx: *mut LpgzCCtx,
    dst: *mut c_void,
    dst_capacity: usize,
    src: *const c_void,
    src_size: usize,
    compression_level: c_int,
) -> usize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if cctx.is_null() {
            return encode_error(ERR_NULL_POINTER);
        }
        let input = match input_slice(src, src_size) {
            Ok(s) => s,
            Err(e) => return e,
        };
        let state = &mut *cctx;
        state.opts.level = compression_level;
        match engine::compress_frame_with_ctx(
            state.model.as_ref(),
            &mut state.ctx,
            input,
            &state.opts,
        ) {
            Ok(compressed) => write_output(dst, dst_capacity, &compressed),
            Err(_) => encode_error(ERR_GENERIC),
        }
    }));
    res.unwrap_or_else(|_| encode_error(ERR_GENERIC))
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_createDCtx() -> *mut LpgzDCtx {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let dctx = Box::new(LpgzDCtx {
            model: ModelRef::Static(Model::default_embedded()),
            ctx: WorkerContext::new(),
        });
        Box::into_raw(dctx)
    }));
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_createDCtxWithModel(model_path: *const c_char) -> *mut LpgzDCtx {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Ok(model) = load_model_from_cpath(model_path) else {
            return std::ptr::null_mut();
        };
        let dctx = Box::new(LpgzDCtx {
            model,
            ctx: WorkerContext::new(),
        });
        Box::into_raw(dctx)
    }));
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_createDCtxWithModelBytes(
    model_data: *const c_void,
    model_size: usize,
) -> *mut LpgzDCtx {
    let res = catch_unwind(AssertUnwindSafe(|| {
        let Ok(model) = load_model_from_bytes(model_data, model_size) else {
            return std::ptr::null_mut();
        };
        let dctx = Box::new(LpgzDCtx {
            model,
            ctx: WorkerContext::new(),
        });
        Box::into_raw(dctx)
    }));
    res.unwrap_or(std::ptr::null_mut())
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_getDCtxModelId(dctx: *const LpgzDCtx) -> u32 {
    if dctx.is_null() {
        return 0;
    }
    catch_unwind(AssertUnwindSafe(|| (*dctx).model.as_ref().model_id())).unwrap_or(0)
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_freeDCtx(dctx: *mut LpgzDCtx) -> usize {
    if !dctx.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(dctx));
        }));
    }
    0
}

#[no_mangle]
pub unsafe extern "C" fn LPGZ_decompressDCtx(
    dctx: *mut LpgzDCtx,
    dst: *mut c_void,
    dst_capacity: usize,
    src: *const c_void,
    src_size: usize,
) -> usize {
    let res = catch_unwind(AssertUnwindSafe(|| {
        if dctx.is_null() {
            return encode_error(ERR_NULL_POINTER);
        }
        let input = match input_slice(src, src_size) {
            Ok(s) => s,
            Err(e) => return e,
        };
        if let Some(expected) = engine::frame_content_size(input) {
            if expected > dst_capacity as u64 {
                return encode_error(ERR_DST_SIZE_TOO_SMALL);
            }
        }
        let state = &mut *dctx;
        match engine::decompress_frame_with_ctx(state.model.as_ref(), &mut state.ctx, input) {
            Ok(decoded) => write_output(dst, dst_capacity, &decoded),
            Err(msg) => classify_decompress_error(&msg),
        }
    }));
    res.unwrap_or_else(|_| encode_error(ERR_GENERIC))
}

// ---------------------------------------------------------------------------
// Optional drop-in ZSTD_* C ABI (enabled via feature = "zstd-symbols")
// ---------------------------------------------------------------------------

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_versionNumber() -> u32 {
    LPGZ_versionNumber()
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_versionString() -> *const c_char {
    LPGZ_versionString()
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_compress(
    dst: *mut c_void,
    dst_capacity: usize,
    src: *const c_void,
    src_size: usize,
    compression_level: c_int,
) -> usize {
    LPGZ_compress(dst, dst_capacity, src, src_size, compression_level)
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_decompress(
    dst: *mut c_void,
    dst_capacity: usize,
    src: *const c_void,
    compressed_size: usize,
) -> usize {
    LPGZ_decompress(dst, dst_capacity, src, compressed_size)
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_compressBound(src_size: usize) -> usize {
    LPGZ_compressBound(src_size)
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_getFrameContentSize(src: *const c_void, src_size: usize) -> u64 {
    LPGZ_getFrameContentSize(src, src_size)
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_isError(code: usize) -> u32 {
    LPGZ_isError(code)
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_getErrorName(code: usize) -> *const c_char {
    LPGZ_getErrorName(code)
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_createCCtx() -> *mut LpgzCCtx {
    LPGZ_createCCtx()
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_freeCCtx(cctx: *mut LpgzCCtx) -> usize {
    LPGZ_freeCCtx(cctx)
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_compressCCtx(
    cctx: *mut LpgzCCtx,
    dst: *mut c_void,
    dst_capacity: usize,
    src: *const c_void,
    src_size: usize,
    compression_level: c_int,
) -> usize {
    LPGZ_compressCCtx(cctx, dst, dst_capacity, src, src_size, compression_level)
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_createDCtx() -> *mut LpgzDCtx {
    LPGZ_createDCtx()
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_freeDCtx(dctx: *mut LpgzDCtx) -> usize {
    LPGZ_freeDCtx(dctx)
}

#[cfg(feature = "zstd-symbols")]
#[no_mangle]
pub unsafe extern "C" fn ZSTD_decompressDCtx(
    dctx: *mut LpgzDCtx,
    dst: *mut c_void,
    dst_capacity: usize,
    src: *const c_void,
    src_size: usize,
) -> usize {
    LPGZ_decompressDCtx(dctx, dst, dst_capacity, src, src_size)
}
