//! NVIDIA CUDA GPU backend — zero external crate dependencies, zero link-time SDK dependency.
//!
//! Dynamically probes `libcuda.so.1` (Linux) or `nvcuda.dll` (Windows) via `dlopen` /
//! `LoadLibraryA` to query `cuInit`, `cuDeviceGetCount`, and `cuDeviceGetName`.

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "cuda",
    not(feature = "cpu-only")
))]
mod imp {
    use std::ffi::{c_char, c_int, c_uint, CStr};
    use std::mem::transmute;
    use std::sync::OnceLock;

    /// Embedded CUDA C++ compute kernel source (`shaders/neon_fw.cu`).
    #[allow(dead_code)]
    pub const CUDA_KERNEL_SOURCE: &str = include_str!("../../../shaders/neon_fw.cu");

    type CuInitFn = unsafe extern "system" fn(c_uint) -> c_int;
    type CuDeviceGetCountFn = unsafe extern "system" fn(*mut c_int) -> c_int;
    type CuDeviceGetFn = unsafe extern "system" fn(*mut c_int, c_int) -> c_int;
    type CuDeviceGetNameFn = unsafe extern "system" fn(*mut c_char, c_int, c_int) -> c_int;

    #[cfg(target_os = "linux")]
    mod dynlib {
        use std::ffi::{c_char, c_int, c_void};

        const RTLD_LAZY: c_int = 1;

        #[link(name = "dl")]
        unsafe extern "C" {
            fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            fn dlclose(handle: *mut c_void) -> c_int;
        }

        pub unsafe fn open_cuda() -> *mut c_void {
            let h = unsafe { dlopen(b"libcuda.so.1\0".as_ptr() as *const c_char, RTLD_LAZY) };
            if !h.is_null() {
                return h;
            }
            unsafe { dlopen(b"libcuda.so\0".as_ptr() as *const c_char, RTLD_LAZY) }
        }

        pub unsafe fn sym(handle: *mut c_void, name: &[u8]) -> *mut c_void {
            unsafe { dlsym(handle, name.as_ptr() as *const c_char) }
        }

        pub unsafe fn close(handle: *mut c_void) {
            if !handle.is_null() {
                unsafe { dlclose(handle) };
            }
        }
    }

    #[cfg(target_os = "windows")]
    mod dynlib {
        use std::ffi::{c_char, c_int, c_void};

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn LoadLibraryA(lp_lib_file_name: *const c_char) -> *mut c_void;
            fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
            fn FreeLibrary(h_lib_module: *mut c_void) -> c_int;
        }

        pub unsafe fn open_cuda() -> *mut c_void {
            unsafe { LoadLibraryA(b"nvcuda.dll\0".as_ptr() as *const c_char) }
        }

        pub unsafe fn sym(handle: *mut c_void, name: &[u8]) -> *mut c_void {
            unsafe { GetProcAddress(handle, name.as_ptr() as *const c_char) }
        }

        pub unsafe fn close(handle: *mut c_void) {
            if !handle.is_null() {
                unsafe { FreeLibrary(handle) };
            }
        }
    }

    fn probe_cuda_device() -> Option<String> {
        unsafe {
            let handle = dynlib::open_cuda();
            if handle.is_null() {
                return None;
            }

            let res = (|| -> Option<String> {
                let p_init = dynlib::sym(handle, b"cuInit\0");
                let p_count = dynlib::sym(handle, b"cuDeviceGetCount\0");
                let p_get = dynlib::sym(handle, b"cuDeviceGet\0");
                let p_name = dynlib::sym(handle, b"cuDeviceGetName\0");
                if p_init.is_null() || p_count.is_null() || p_get.is_null() || p_name.is_null() {
                    return None;
                }

                let cu_init: CuInitFn = transmute(p_init);
                let cu_count: CuDeviceGetCountFn = transmute(p_count);
                let cu_get: CuDeviceGetFn = transmute(p_get);
                let cu_name: CuDeviceGetNameFn = transmute(p_name);

                if cu_init(0) != 0 {
                    return None;
                }

                let mut count: c_int = 0;
                if cu_count(&mut count) != 0 || count <= 0 {
                    return None;
                }

                let mut dev: c_int = 0;
                if cu_get(&mut dev, 0) != 0 {
                    return None;
                }

                let mut buf = [0u8; 256];
                if cu_name(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, dev) != 0 {
                    return Some(format!("CUDA GPU ({} device(s))", count));
                }
                buf[255] = 0;
                let name = CStr::from_ptr(buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .trim()
                    .to_string();
                if name.is_empty() {
                    Some(format!("CUDA GPU ({} device(s))", count))
                } else {
                    Some(name)
                }
            })();

            dynlib::close(handle);
            res
        }
    }

    static CUDA_DEVICE: OnceLock<Option<String>> = OnceLock::new();

    pub fn is_available() -> bool {
        CUDA_DEVICE.get_or_init(probe_cuda_device).is_some()
    }

    pub fn device_info() -> Option<String> {
        CUDA_DEVICE.get_or_init(probe_cuda_device).clone()
    }

    pub fn backbone_warmup_batch(_model_fe: &[u16], _contexts: &[u32]) -> Option<Vec<[f32; 32]>> {
        // Precompiled PTX/NVRTC dispatch is optional; return None so caller uses CPU SIMD.
        None
    }

    pub fn compress_blocks_gpu(_blocks: &[&[u8]]) -> Option<Vec<Vec<u8>>> {
        // Precompiled PTX/NVRTC dispatch for neon_fw_compress_blocks_gpu; falls back cleanly.
        None
    }

    pub fn decompress_blocks_gpu(_payloads: &[(&[u8], usize)]) -> Option<Vec<Vec<u8>>> {
        // Precompiled PTX/NVRTC dispatch for neon_fw_decompress_blocks_gpu; falls back cleanly.
        None
    }
}

#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "cuda",
    not(feature = "cpu-only")
)))]
mod imp {
    #[inline]
    pub fn is_available() -> bool {
        false
    }

    #[inline]
    pub fn device_info() -> Option<String> {
        None
    }

    #[inline]
    pub fn backbone_warmup_batch(_model_fe: &[u16], _contexts: &[u32]) -> Option<Vec<[f32; 32]>> {
        None
    }

    #[inline]
    pub fn compress_blocks_gpu(_blocks: &[&[u8]]) -> Option<Vec<Vec<u8>>> {
        None
    }

    #[inline]
    pub fn decompress_blocks_gpu(_payloads: &[(&[u8], usize)]) -> Option<Vec<Vec<u8>>> {
        None
    }
}

pub use imp::{
    backbone_warmup_batch, compress_blocks_gpu, decompress_blocks_gpu, device_info, is_available,
};
