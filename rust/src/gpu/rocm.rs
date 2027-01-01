//! AMD ROCm/HIP GPU backend — zero external crate dependencies, zero link-time SDK dependency.
//!
//! Dynamically probes `libamdhip64.so` (Linux) or `amdhip64.dll` (Windows) via `dlopen` /
//! `LoadLibraryA` to query `hipGetDeviceCount` and `hipGetDeviceProperties`.

#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "rocm",
    not(feature = "cpu-only")
))]
mod imp {
    use std::ffi::{c_char, c_int, c_void, CStr};
    use std::mem::transmute;
    use std::sync::OnceLock;

    /// Embedded ROCm/HIP C++ compute kernel source (`shaders/neon_fw.hip`).
    #[allow(dead_code)]
    pub const ROCM_KERNEL_SOURCE: &str = include_str!("../../../shaders/neon_fw.hip");

    type HipGetDeviceCountFn = unsafe extern "C" fn(*mut c_int) -> c_int;
    type HipGetDevicePropertiesFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;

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

        pub unsafe fn open_rocm() -> *mut c_void {
            for candidate in [
                b"libamdhip64.so\0".as_slice(),
                b"libamdhip64.so.6\0".as_slice(),
                b"libamdhip64.so.5\0".as_slice(),
            ] {
                let h = unsafe { dlopen(candidate.as_ptr() as *const c_char, RTLD_LAZY) };
                if !h.is_null() {
                    return h;
                }
            }
            std::ptr::null_mut()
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

        pub unsafe fn open_rocm() -> *mut c_void {
            unsafe { LoadLibraryA(b"amdhip64.dll\0".as_ptr() as *const c_char) }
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

    fn probe_rocm_device() -> Option<String> {
        unsafe {
            let handle = dynlib::open_rocm();
            if handle.is_null() {
                return None;
            }

            let res = (|| -> Option<String> {
                let p_count = dynlib::sym(handle, b"hipGetDeviceCount\0");
                let p_props = dynlib::sym(handle, b"hipGetDeviceProperties\0");
                if p_count.is_null() || p_props.is_null() {
                    return None;
                }

                let hip_count: HipGetDeviceCountFn = transmute(p_count);
                let hip_props: HipGetDevicePropertiesFn = transmute(p_props);

                let mut count: c_int = 0;
                if hip_count(&mut count) != 0 || count <= 0 {
                    return None;
                }

                // `hipDeviceProp_t` starts with `char name[256]` across all ROCm versions.
                // Allocate 4096 bytes of zeroed headroom to prevent overflow across ABI revisions.
                let mut prop_buf = [0u8; 4096];
                if hip_props(prop_buf.as_mut_ptr() as *mut c_void, 0) != 0 {
                    return Some(format!("AMD ROCm GPU ({} device(s))", count));
                }
                prop_buf[255] = 0;
                let name = CStr::from_ptr(prop_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .trim()
                    .to_string();
                if name.is_empty() {
                    Some(format!("AMD ROCm GPU ({} device(s))", count))
                } else {
                    Some(name)
                }
            })();

            dynlib::close(handle);
            res
        }
    }

    static ROCM_DEVICE: OnceLock<Option<String>> = OnceLock::new();

    pub fn is_available() -> bool {
        ROCM_DEVICE.get_or_init(probe_rocm_device).is_some()
    }

    pub fn device_info() -> Option<String> {
        ROCM_DEVICE.get_or_init(probe_rocm_device).clone()
    }

    pub fn backbone_warmup_batch(_model_fe: &[u16], _contexts: &[u32]) -> Option<Vec<[f32; 32]>> {
        // Precompiled HSACO/hiprtc dispatch is optional; return None so caller uses CPU SIMD.
        None
    }

    pub fn compress_blocks_gpu(_blocks: &[&[u8]]) -> Option<Vec<Vec<u8>>> {
        // Precompiled HSACO/hiprtc dispatch for neon_fw_compress_blocks_gpu; falls back cleanly.
        None
    }

    pub fn decompress_blocks_gpu(_payloads: &[(&[u8], usize)]) -> Option<Vec<Vec<u8>>> {
        // Precompiled HSACO/hiprtc dispatch for neon_fw_decompress_blocks_gpu; falls back cleanly.
        None
    }
}

#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    feature = "rocm",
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
