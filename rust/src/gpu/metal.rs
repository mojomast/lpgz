//! Apple Metal GPU backend — zero external crate dependencies.
//!
//! Uses direct Objective-C runtime FFI (`MTLCreateSystemDefaultDevice`, `objc_msgSend`,
//! `sel_registerName`) to query the live Apple GPU, compile `shaders/neon_fw.metal` at
//! runtime via `newLibraryWithSource:options:error:`, and dispatch real compute pipelines.

#[cfg(all(target_os = "macos", feature = "metal", not(feature = "cpu-only")))]
mod imp {
    use std::ffi::{c_char, c_int, c_void, CStr};
    use std::mem::transmute;
    use std::ptr;
    use std::sync::OnceLock;

    const METAL_SHADER_SOURCE: &str = include_str!("../../../shaders/neon_fw.metal");
    const FE_TABLE_LEN: usize = 5 * 256 * 32; // 40,960 FP16 values
    const SC_BYTES: usize = 256;
    const SC_MAX_CHUNK_OUT: usize = 4 + 512 * 2; // 1,028 bytes worst-case per 256 B chunk
    const NS_UTF8_STRING_ENCODING: usize = 4;
    const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
    const RTLD_LAZY: c_int = 0x1;

    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    struct MTLSize {
        width: usize,
        height: usize,
        depth: usize,
    }

    // libSystem.B.dylib provides dlopen/dlsym on macOS without linking Metal/Foundation/objc.
    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    struct MetalDyn {
        mtl_create_system_default_device: unsafe extern "C" fn() -> *mut c_void,
        objc_get_class: unsafe extern "C" fn(*const c_char) -> *mut c_void,
        sel_register_name: unsafe extern "C" fn(*const c_char) -> *mut c_void,
        objc_msg_send: *const c_void,
        autorelease_pool_push: unsafe extern "C" fn() -> *mut c_void,
        autorelease_pool_pop: unsafe extern "C" fn(*mut c_void),
    }

    unsafe impl Send for MetalDyn {}
    unsafe impl Sync for MetalDyn {}

    impl MetalDyn {
        fn load() -> Result<Self, String> {
            unsafe {
                let metal_lib = dlopen(
                    b"/System/Library/Frameworks/Metal.framework/Metal\0".as_ptr() as *const c_char,
                    RTLD_LAZY,
                );
                if metal_lib.is_null() {
                    return Err("dlopen(Metal.framework) failed".to_string());
                }
                let foundation_lib = dlopen(
                    b"/System/Library/Frameworks/Foundation.framework/Foundation\0".as_ptr()
                        as *const c_char,
                    RTLD_LAZY,
                );
                if foundation_lib.is_null() {
                    return Err("dlopen(Foundation.framework) failed".to_string());
                }
                let objc_lib = dlopen(
                    b"/usr/lib/libobjc.A.dylib\0".as_ptr() as *const c_char,
                    RTLD_LAZY,
                );
                if objc_lib.is_null() {
                    return Err("dlopen(libobjc.A.dylib) failed".to_string());
                }

                let p_create = dlsym(
                    metal_lib,
                    b"MTLCreateSystemDefaultDevice\0".as_ptr() as *const c_char,
                );
                let p_get_class = dlsym(objc_lib, b"objc_getClass\0".as_ptr() as *const c_char);
                let p_sel = dlsym(objc_lib, b"sel_registerName\0".as_ptr() as *const c_char);
                let p_msg_send = dlsym(objc_lib, b"objc_msgSend\0".as_ptr() as *const c_char);
                let p_pool_push = dlsym(
                    objc_lib,
                    b"objc_autoreleasePoolPush\0".as_ptr() as *const c_char,
                );
                let p_pool_pop = dlsym(
                    objc_lib,
                    b"objc_autoreleasePoolPop\0".as_ptr() as *const c_char,
                );

                if p_create.is_null()
                    || p_get_class.is_null()
                    || p_sel.is_null()
                    || p_msg_send.is_null()
                    || p_pool_push.is_null()
                    || p_pool_pop.is_null()
                {
                    return Err("dlsym failed for Metal/ObjC runtime symbols".to_string());
                }

                Ok(MetalDyn {
                    mtl_create_system_default_device: transmute(p_create),
                    objc_get_class: transmute(p_get_class),
                    sel_register_name: transmute(p_sel),
                    objc_msg_send: p_msg_send as *const c_void,
                    autorelease_pool_push: transmute(p_pool_push),
                    autorelease_pool_pop: transmute(p_pool_pop),
                })
            }
        }

        #[inline]
        unsafe fn sel(&self, name: &[u8]) -> *mut c_void {
            unsafe { (self.sel_register_name)(name.as_ptr() as *const c_char) }
        }

        #[inline]
        unsafe fn msg0_id(&self, obj: *mut c_void, s: *mut c_void) -> *mut c_void {
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
                unsafe { transmute(self.objc_msg_send) };
            unsafe { f(obj, s) }
        }

        #[inline]
        unsafe fn msg0_void(&self, obj: *mut c_void, s: *mut c_void) {
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void) =
                unsafe { transmute(self.objc_msg_send) };
            unsafe { f(obj, s) }
        }

        #[inline]
        unsafe fn msg0_cstr(&self, obj: *mut c_void, s: *mut c_void) -> *const c_char {
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void) -> *const c_char =
                unsafe { transmute(self.objc_msg_send) };
            unsafe { f(obj, s) }
        }

        #[inline]
        unsafe fn msg1_id(
            &self,
            obj: *mut c_void,
            s: *mut c_void,
            a1: *mut c_void,
        ) -> *mut c_void {
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void =
                unsafe { transmute(self.objc_msg_send) };
            unsafe { f(obj, s, a1) }
        }

        #[inline]
        unsafe fn msg1_void(&self, obj: *mut c_void, s: *mut c_void, a1: *mut c_void) {
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) =
                unsafe { transmute(self.objc_msg_send) };
            unsafe { f(obj, s, a1) }
        }

        #[inline]
        unsafe fn release(&self, obj: *mut c_void) {
            if !obj.is_null() {
                unsafe { self.msg0_void(obj, self.sel(b"release\0")) };
            }
        }

        /// Create an owned (retained) `NSString` from a Rust `&str`. Caller must `release`.
        unsafe fn nsstring_from_str(&self, text: &str) -> *mut c_void {
            let cls = unsafe { (self.objc_get_class)(b"NSString\0".as_ptr() as *const c_char) };
            let alloc = unsafe { self.msg0_id(cls, self.sel(b"alloc\0")) };
            let f: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                usize,
                usize,
            ) -> *mut c_void = unsafe { transmute(self.objc_msg_send) };
            unsafe {
                f(
                    alloc,
                    self.sel(b"initWithBytes:length:encoding:\0"),
                    text.as_ptr() as *const c_void,
                    text.len(),
                    NS_UTF8_STRING_ENCODING,
                )
            }
        }

        unsafe fn nsstring_to_string(&self, ns: *mut c_void) -> String {
            if ns.is_null() {
                return String::new();
            }
            let cstr = unsafe { self.msg0_cstr(ns, self.sel(b"UTF8String\0")) };
            if cstr.is_null() {
                return String::new();
            }
            unsafe { CStr::from_ptr(cstr) }.to_string_lossy().into_owned()
        }

        unsafe fn nserror_description(&self, err: *mut c_void) -> String {
            if err.is_null() {
                return "unknown Metal error".to_string();
            }
            let desc = unsafe { self.msg0_id(err, self.sel(b"localizedDescription\0")) };
            unsafe { self.nsstring_to_string(desc) }
        }

        unsafe fn new_buffer_with_bytes(
            &self,
            device: *mut c_void,
            data: *const c_void,
            len: usize,
        ) -> *mut c_void {
            let f: unsafe extern "C" fn(
                *mut c_void,
                *mut c_void,
                *const c_void,
                usize,
                usize,
            ) -> *mut c_void = unsafe { transmute(self.objc_msg_send) };
            unsafe {
                f(
                    device,
                    self.sel(b"newBufferWithBytes:length:options:\0"),
                    data,
                    len.max(4),
                    MTL_RESOURCE_STORAGE_MODE_SHARED,
                )
            }
        }

        unsafe fn new_buffer_with_length(&self, device: *mut c_void, len: usize) -> *mut c_void {
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, usize) -> *mut c_void =
                unsafe { transmute(self.objc_msg_send) };
            unsafe {
                f(
                    device,
                    self.sel(b"newBufferWithLength:options:\0"),
                    len.max(4),
                    MTL_RESOURCE_STORAGE_MODE_SHARED,
                )
            }
        }

        unsafe fn set_buffer(&self, encoder: *mut c_void, buf: *mut c_void, index: usize) {
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void, usize, usize) =
                unsafe { transmute(self.objc_msg_send) };
            unsafe { f(encoder, self.sel(b"setBuffer:offset:atIndex:\0"), buf, 0, index) }
        }

        unsafe fn set_bytes(
            &self,
            encoder: *mut c_void,
            ptr: *const c_void,
            len: usize,
            index: usize,
        ) {
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void, *const c_void, usize, usize) =
                unsafe { transmute(self.objc_msg_send) };
            unsafe { f(encoder, self.sel(b"setBytes:length:atIndex:\0"), ptr, len, index) }
        }

        unsafe fn dispatch_threadgroups(&self, encoder: *mut c_void, grid: MTLSize, tg: MTLSize) {
            let f: unsafe extern "C" fn(*mut c_void, *mut c_void, MTLSize, MTLSize) =
                unsafe { transmute(self.objc_msg_send) };
            unsafe {
                f(
                    encoder,
                    self.sel(b"dispatchThreadgroups:threadsPerThreadgroup:\0"),
                    grid,
                    tg,
                )
            }
        }
    }

    static METAL_DYN: OnceLock<Result<MetalDyn, String>> = OnceLock::new();

    fn get_dyn() -> Result<&'static MetalDyn, String> {
        METAL_DYN
            .get_or_init(MetalDyn::load)
            .as_ref()
            .map_err(|e| e.clone())
    }

    struct AutoreleasePool {
        ptr: *mut c_void,
        pop: unsafe extern "C" fn(*mut c_void),
    }

    impl AutoreleasePool {
        fn new(d: &MetalDyn) -> Self {
            Self {
                ptr: unsafe { (d.autorelease_pool_push)() },
                pop: d.autorelease_pool_pop,
            }
        }
    }

    impl Drop for AutoreleasePool {
        fn drop(&mut self) {
            unsafe { (self.pop)(self.ptr) };
        }
    }

    struct MetalContext {
        d: &'static MetalDyn,
        device: *mut c_void,
        queue: *mut c_void,
        backbone_pso: *mut c_void,
        block_predict_pso: *mut c_void,
        compress_blocks_pso: *mut c_void,
        decompress_blocks_pso: *mut c_void,
        device_name: String,
    }

    // Apple documents MTLDevice, MTLCommandQueue, and MTLComputePipelineState as thread-safe.
    unsafe impl Send for MetalContext {}
    unsafe impl Sync for MetalContext {}

    impl MetalContext {
        fn init() -> Result<Self, String> {
            let d = get_dyn()?;
            let _pool = AutoreleasePool::new(d);
            unsafe {
                let device = (d.mtl_create_system_default_device)();
                if device.is_null() {
                    return Err("MTLCreateSystemDefaultDevice returned null".to_string());
                }

                let name_ns = d.msg0_id(device, d.sel(b"name\0"));
                let device_name = d.nsstring_to_string(name_ns);

                let queue = d.msg0_id(device, d.sel(b"newCommandQueue\0"));
                if queue.is_null() {
                    d.release(device);
                    return Err("failed to create MTLCommandQueue".to_string());
                }

                // Compile embedded MSL shader at runtime via newLibraryWithSource:options:error:
                let src_ns = d.nsstring_from_str(METAL_SHADER_SOURCE);
                let opts_cls = (d.objc_get_class)(b"MTLCompileOptions\0".as_ptr() as *const c_char);
                let opts = d.msg0_id(opts_cls, d.sel(b"new\0"));
                if !opts.is_null() {
                    let set_bool: unsafe extern "C" fn(*mut c_void, *mut c_void, bool) =
                        transmute(d.objc_msg_send);
                    set_bool(opts, d.sel(b"setFastMathEnabled:\0"), false);
                }
                let mut err: *mut c_void = ptr::null_mut();
                let new_lib: unsafe extern "C" fn(
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    *mut c_void,
                    *mut *mut c_void,
                ) -> *mut c_void = transmute(d.objc_msg_send);
                let library = new_lib(
                    device,
                    d.sel(b"newLibraryWithSource:options:error:\0"),
                    src_ns,
                    opts,
                    &mut err,
                );
                d.release(opts);
                d.release(src_ns);

                if library.is_null() {
                    let msg = d.nserror_description(err);
                    d.release(queue);
                    d.release(device);
                    return Err(format!("Metal shader compilation failed: {}", msg));
                }

                let backbone_pso = match build_pso(d, device, library, "neon_fw_backbone_batch") {
                    Ok(p) => p,
                    Err(e) => {
                        d.release(library);
                        d.release(queue);
                        d.release(device);
                        return Err(e);
                    }
                };

                let block_predict_pso =
                    match build_pso(d, device, library, "neon_fw_block_predict") {
                        Ok(p) => p,
                        Err(e) => {
                            d.release(backbone_pso);
                            d.release(library);
                            d.release(queue);
                            d.release(device);
                            return Err(e);
                        }
                    };

                let compress_blocks_pso =
                    match build_pso(d, device, library, "neon_fw_compress_blocks_gpu") {
                        Ok(p) => p,
                        Err(e) => {
                            d.release(block_predict_pso);
                            d.release(backbone_pso);
                            d.release(library);
                            d.release(queue);
                            d.release(device);
                            return Err(e);
                        }
                    };

                let decompress_blocks_pso =
                    match build_pso(d, device, library, "neon_fw_decompress_blocks_gpu") {
                        Ok(p) => p,
                        Err(e) => {
                            d.release(compress_blocks_pso);
                            d.release(block_predict_pso);
                            d.release(backbone_pso);
                            d.release(library);
                            d.release(queue);
                            d.release(device);
                            return Err(e);
                        }
                    };

                d.release(library);

                Ok(MetalContext {
                    d,
                    device,
                    queue,
                    backbone_pso,
                    block_predict_pso,
                    compress_blocks_pso,
                    decompress_blocks_pso,
                    device_name,
                })
            }
        }
    }

    unsafe fn build_pso(
        d: &MetalDyn,
        device: *mut c_void,
        library: *mut c_void,
        fn_name: &str,
    ) -> Result<*mut c_void, String> {
        let fn_ns = unsafe { d.nsstring_from_str(fn_name) };
        let func = unsafe { d.msg1_id(library, d.sel(b"newFunctionWithName:\0"), fn_ns) };
        unsafe { d.release(fn_ns) };
        if func.is_null() {
            return Err(format!("Metal kernel function '{}' not found", fn_name));
        }

        let mut err: *mut c_void = ptr::null_mut();
        let new_pso: unsafe extern "C" fn(
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *mut *mut c_void,
        ) -> *mut c_void = unsafe { transmute(d.objc_msg_send) };
        let pso = unsafe {
            new_pso(
                device,
                d.sel(b"newComputePipelineStateWithFunction:error:\0"),
                func,
                &mut err,
            )
        };
        unsafe { d.release(func) };
        if pso.is_null() {
            let msg = unsafe { d.nserror_description(err) };
            return Err(format!("Metal PSO creation for '{}' failed: {}", fn_name, msg));
        }
        Ok(pso)
    }

    static METAL_CTX: OnceLock<Result<MetalContext, String>> = OnceLock::new();

    fn get_context() -> Result<&'static MetalContext, String> {
        METAL_CTX
            .get_or_init(MetalContext::init)
            .as_ref()
            .map_err(|e| e.clone())
    }

    pub fn is_available() -> bool {
        get_context().is_ok()
    }

    pub fn device_info() -> Option<String> {
        get_context().ok().map(|ctx| ctx.device_name.clone())
    }

    pub fn backbone_warmup_batch(model_fe: &[u16], contexts: &[u32]) -> Option<Vec<[f32; 32]>> {
        if model_fe.len() < FE_TABLE_LEN {
            return None;
        }
        if contexts.is_empty() {
            return Some(Vec::new());
        }

        let ctx = get_context().ok()?;
        let d = ctx.d;
        let _pool = AutoreleasePool::new(d);
        let n_contexts = contexts.len() as u32;

        unsafe {
            let fe_buf = d.new_buffer_with_bytes(
                ctx.device,
                model_fe.as_ptr() as *const c_void,
                FE_TABLE_LEN * std::mem::size_of::<u16>(),
            );
            let ctx_buf = d.new_buffer_with_bytes(
                ctx.device,
                contexts.as_ptr() as *const c_void,
                contexts.len() * std::mem::size_of::<u32>(),
            );
            let out_bytes = contexts.len() * 32 * std::mem::size_of::<f32>();
            let out_buf = d.new_buffer_with_length(ctx.device, out_bytes);

            if fe_buf.is_null() || ctx_buf.is_null() || out_buf.is_null() {
                d.release(fe_buf);
                d.release(ctx_buf);
                d.release(out_buf);
                return None;
            }

            let cmd_buf = d.msg0_id(ctx.queue, d.sel(b"commandBuffer\0"));
            let encoder = d.msg0_id(cmd_buf, d.sel(b"computeCommandEncoder\0"));
            if cmd_buf.is_null() || encoder.is_null() {
                d.release(fe_buf);
                d.release(ctx_buf);
                d.release(out_buf);
                return None;
            }

            d.msg1_void(encoder, d.sel(b"setComputePipelineState:\0"), ctx.backbone_pso);
            d.set_buffer(encoder, fe_buf, 0);
            d.set_buffer(encoder, ctx_buf, 1);
            d.set_buffer(encoder, out_buf, 2);
            d.set_bytes(
                encoder,
                &n_contexts as *const u32 as *const c_void,
                std::mem::size_of::<u32>(),
                3,
            );

            // 1 threadgroup of 32 threads per context (matches Apple GPU SIMD width = 32).
            d.dispatch_threadgroups(
                encoder,
                MTLSize {
                    width: contexts.len(),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );

            d.msg0_void(encoder, d.sel(b"endEncoding\0"));
            d.msg0_void(cmd_buf, d.sel(b"commit\0"));
            d.msg0_void(cmd_buf, d.sel(b"waitUntilCompleted\0"));

            let out_ptr = d.msg0_id(out_buf, d.sel(b"contents\0")) as *const [f32; 32];
            let result = if out_ptr.is_null() {
                None
            } else {
                Some(std::slice::from_raw_parts(out_ptr, contexts.len()).to_vec())
            };

            d.release(fe_buf);
            d.release(ctx_buf);
            d.release(out_buf);
            result
        }
    }

    // Minimal IEEE-754 f32 <-> f16 helpers for self-test verification (zero external crates).
    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 0 {
            return sign;
        }
        if exp == 0xFF {
            return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp >= 31 {
            return sign | 0x7C00;
        }
        if new_exp <= 0 {
            return sign;
        }
        sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
    }

    fn f16_to_f32(h: u16) -> f32 {
        let sign = ((h as u32) & 0x8000) << 16;
        let exp = ((h >> 10) & 0x1F) as i32;
        let mant = (h & 0x03FF) as u32;
        let bits = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                // Subnormal
                let mut m = mant;
                let mut e = -14;
                while (m & 0x0400) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                m &= 0x03FF;
                sign | (((e + 127) as u32) << 23) | (m << 13)
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (mant << 13)
        } else {
            sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13)
        };
        f32::from_bits(bits)
    }

    fn silu_ref(x: f32) -> f32 {
        let nx = (-x).clamp(-10.0, 10.0);
        x / (1.0 + nx.exp())
    }

    /// Live Metal compute dispatch self-test exercising both kernels on the Apple GPU.
    pub fn selftest() -> Result<String, String> {
        let ctx = get_context()?;

        // --- Test 1: neon_fw_backbone_batch ---
        let mut fe = vec![0u16; FE_TABLE_LEN];
        let stride = 256 * 32;
        let contexts: [u32; 4] = [
            0x04_03_02_01,
            0xAA_55_10_20,
            0xFF_00_7F_80,
            0x12_34_56_78,
        ];

        // Populate deterministic FP16 entries for the queried rows.
        for (c_idx, &packed) in contexts.iter().enumerate() {
            let p1 = (packed & 255) as usize;
            let p2 = ((packed >> 8) & 255) as usize;
            let p3 = ((packed >> 16) & 255) as usize;
            let p4 = ((packed >> 24) & 255) as usize;
            let delta = p1.wrapping_sub(p2) & 255;
            let rows = [p1, p2, p3, p4, delta];
            for (t, &row) in rows.iter().enumerate() {
                for j in 0..32 {
                    let val = ((c_idx as f32 + 1.0) * 0.125 + (t as f32 - 2.0) * 0.15)
                        * ((j as f32 - 15.5) * 0.0625);
                    fe[t * stride + row * 32 + j] = f32_to_f16(val);
                }
            }
        }

        let gpu_hidden = backbone_warmup_batch(&fe, &contexts)
            .ok_or_else(|| "neon_fw_backbone_batch dispatch failed".to_string())?;
        if gpu_hidden.len() != contexts.len() {
            return Err(format!(
                "backbone output len mismatch: got {}, expected {}",
                gpu_hidden.len(),
                contexts.len()
            ));
        }

        let mut max_bb_err = 0.0f32;
        for (c_idx, &packed) in contexts.iter().enumerate() {
            let p1 = (packed & 255) as usize;
            let p2 = ((packed >> 8) & 255) as usize;
            let p3 = ((packed >> 16) & 255) as usize;
            let p4 = ((packed >> 24) & 255) as usize;
            let delta = p1.wrapping_sub(p2) & 255;
            for j in 0..32 {
                let acc = f16_to_f32(fe[0 * stride + p1 * 32 + j])
                    + f16_to_f32(fe[1 * stride + p2 * 32 + j])
                    + f16_to_f32(fe[2 * stride + p3 * 32 + j])
                    + f16_to_f32(fe[3 * stride + p4 * 32 + j])
                    + f16_to_f32(fe[4 * stride + delta * 32 + j]);
                let expected = silu_ref(acc);
                let got = gpu_hidden[c_idx][j];
                let err = (got - expected).abs();
                if err > max_bb_err {
                    max_bb_err = err;
                }
                if err > 1e-3 || !got.is_finite() {
                    return Err(format!(
                        "neon_fw_backbone_batch mismatch at ctx={}, j={}: got {}, expected {}",
                        c_idx, j, got, expected
                    ));
                }
            }
        }

        // --- Test 2: neon_fw_block_predict ---
        let n_items: u32 = 2;
        let mut fw_rows = vec![0i8; (n_items as usize) * 5 * 16];
        for item in 0..(n_items as usize) {
            for h in 0..5 {
                for sym in 0..16 {
                    fw_rows[item * 80 + h * 16 + sym] =
                        (((item * 7 + h * 13 + sym * 5) % 41) as i8) - 20;
                }
            }
        }
        // Include a negative gate weight to verify ReLU deadzone clamping.
        let gate_w: Vec<f32> = vec![
            0.8, 0.5, -0.4, 1.2, 0.3, 0.6, // item 0
            -0.2, 1.0, 0.7, 0.0, 0.9, 0.4, // item 1
        ];
        let bb_logits: Vec<f32> = (0..32).map(|k| ((k % 16) as f32 - 7.5) * 0.15).collect();
        let bias: Vec<f32> = (0..32).map(|k| ((k % 16) as f32) * 0.02).collect();

        let (gpu_probs, gpu_cum) =
            dispatch_block_predict(ctx, &fw_rows, &gate_w, &bb_logits, &bias, n_items)?;

        let mut max_prob_err = 0.0f32;
        for item in 0..(n_items as usize) {
            // CPU reference
            let mut logits = [0.0f32; 16];
            let mut max_l = f32::NEG_INFINITY;
            for sym in 0..16 {
                let mut l = bias[item * 16 + sym];
                for h in 0..5 {
                    let gw = gate_w[item * 6 + h].max(0.0);
                    let fw = (fw_rows[item * 80 + h * 16 + sym] as f32) * 0.0625;
                    l += gw * fw;
                }
                l += gate_w[item * 6 + 5].max(0.0) * bb_logits[item * 16 + sym];
                logits[sym] = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let mut exps = [0.0f32; 16];
            let mut sum = 0.0f32;
            for sym in 0..16 {
                exps[sym] = (logits[sym] - max_l).max(-10.0).exp();
                sum += exps[sym];
            }
            let mut prob_sum = 0.0f32;
            for sym in 0..16 {
                let expected = exps[sym] / sum;
                let got = gpu_probs[item * 16 + sym];
                prob_sum += got;
                let err = (got - expected).abs();
                if err > max_prob_err {
                    max_prob_err = err;
                }
                if err > 1e-3 || !got.is_finite() {
                    return Err(format!(
                        "neon_fw_block_predict prob mismatch at item={}, sym={}: got {}, expected {}",
                        item, sym, got, expected
                    ));
                }
            }
            if (prob_sum - 1.0).abs() > 1e-3 {
                return Err(format!(
                    "neon_fw_block_predict prob sum invalid at item={}: {}",
                    item, prob_sum
                ));
            }
            let cum = &gpu_cum[item * 17..(item + 1) * 17];
            if cum[0] != 0 || cum[16] != 4096 {
                return Err(format!(
                    "neon_fw_block_predict CDF endpoints invalid: cum[0]={}, cum[16]={}",
                    cum[0], cum[16]
                ));
            }
            for sym in 0..16 {
                if cum[sym + 1] <= cum[sym] {
                    return Err(format!(
                        "neon_fw_block_predict CDF not strictly increasing at sym={}: {} -> {}",
                        sym,
                        cum[sym],
                        cum[sym + 1]
                    ));
                }
            }
        }

        Ok(format!(
            "Metal GPU self-test PASSED on {} (neon_fw_backbone_batch max_err={:.2e}, neon_fw_block_predict max_err={:.2e}, CDF=4096 verified)",
            ctx.device_name, max_bb_err, max_prob_err
        ))
    }

    fn dispatch_block_predict(
        ctx: &MetalContext,
        fw_rows: &[i8],
        gate_w: &[f32],
        bb_logits: &[f32],
        bias: &[f32],
        n_items: u32,
    ) -> Result<(Vec<f32>, Vec<u16>), String> {
        let d = ctx.d;
        let _pool = AutoreleasePool::new(d);
        unsafe {
            let b_fw = d.new_buffer_with_bytes(
                ctx.device,
                fw_rows.as_ptr() as *const c_void,
                fw_rows.len(),
            );
            let b_gw = d.new_buffer_with_bytes(
                ctx.device,
                gate_w.as_ptr() as *const c_void,
                gate_w.len() * std::mem::size_of::<f32>(),
            );
            let b_bb = d.new_buffer_with_bytes(
                ctx.device,
                bb_logits.as_ptr() as *const c_void,
                bb_logits.len() * std::mem::size_of::<f32>(),
            );
            let b_bi = d.new_buffer_with_bytes(
                ctx.device,
                bias.as_ptr() as *const c_void,
                bias.len() * std::mem::size_of::<f32>(),
            );
            let probs_len = (n_items as usize) * 16;
            let cum_len = (n_items as usize) * 17;
            let b_probs =
                d.new_buffer_with_length(ctx.device, probs_len * std::mem::size_of::<f32>());
            let b_cum = d.new_buffer_with_length(ctx.device, cum_len * std::mem::size_of::<u16>());

            if b_fw.is_null()
                || b_gw.is_null()
                || b_bb.is_null()
                || b_bi.is_null()
                || b_probs.is_null()
                || b_cum.is_null()
            {
                d.release(b_fw);
                d.release(b_gw);
                d.release(b_bb);
                d.release(b_bi);
                d.release(b_probs);
                d.release(b_cum);
                return Err("Metal buffer allocation failed for neon_fw_block_predict".to_string());
            }

            let cmd_buf = d.msg0_id(ctx.queue, d.sel(b"commandBuffer\0"));
            let encoder = d.msg0_id(cmd_buf, d.sel(b"computeCommandEncoder\0"));

            d.msg1_void(
                encoder,
                d.sel(b"setComputePipelineState:\0"),
                ctx.block_predict_pso,
            );
            d.set_buffer(encoder, b_fw, 0);
            d.set_buffer(encoder, b_gw, 1);
            d.set_buffer(encoder, b_bb, 2);
            d.set_buffer(encoder, b_bi, 3);
            d.set_buffer(encoder, b_probs, 4);
            d.set_buffer(encoder, b_cum, 5);
            d.set_bytes(
                encoder,
                &n_items as *const u32 as *const c_void,
                std::mem::size_of::<u32>(),
                6,
            );

            d.dispatch_threadgroups(
                encoder,
                MTLSize {
                    width: n_items as usize,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 16,
                    height: 1,
                    depth: 1,
                },
            );

            d.msg0_void(encoder, d.sel(b"endEncoding\0"));
            d.msg0_void(cmd_buf, d.sel(b"commit\0"));
            d.msg0_void(cmd_buf, d.sel(b"waitUntilCompleted\0"));

            let probs_ptr = d.msg0_id(b_probs, d.sel(b"contents\0")) as *const f32;
            let cum_ptr = d.msg0_id(b_cum, d.sel(b"contents\0")) as *const u16;
            let probs = std::slice::from_raw_parts(probs_ptr, probs_len).to_vec();
            let cum = std::slice::from_raw_parts(cum_ptr, cum_len).to_vec();

            d.release(b_fw);
            d.release(b_gw);
            d.release(b_bb);
            d.release(b_bi);
            d.release(b_probs);
            d.release(b_cum);
            Ok((probs, cum))
        }
    }

    /// Batched multi-block GPU compression on Apple Metal (1 SIMDgroup per block).
    pub fn compress_blocks_gpu(blocks: &[&[u8]]) -> Option<Vec<Vec<u8>>> {
        if blocks.is_empty() {
            return Some(Vec::new());
        }
        let ctx = get_context().ok()?;
        let d = ctx.d;
        let _pool = AutoreleasePool::new(d);

        let n_blocks = blocks.len();
        let n_blocks_u32 = u32::try_from(n_blocks).ok()?;

        let mut in_offsets = Vec::with_capacity(n_blocks);
        let mut in_lens = Vec::with_capacity(n_blocks);
        let mut out_offsets = Vec::with_capacity(n_blocks);
        let mut total_in: usize = 0;
        let mut total_out_cap: usize = 0;

        for blk in blocks {
            in_offsets.push(u32::try_from(total_in).ok()?);
            in_lens.push(u32::try_from(blk.len()).ok()?);
            total_in = total_in.checked_add(blk.len())?;

            out_offsets.push(u32::try_from(total_out_cap).ok()?);
            let cap = if blk.is_empty() {
                0
            } else {
                let n_chunks = blk.len().div_ceil(SC_BYTES);
                (n_chunks * SC_MAX_CHUNK_OUT + 15) & !15
            };
            total_out_cap = total_out_cap.checked_add(cap)?;
        }

        unsafe {
            let b_in = d.new_buffer_with_length(ctx.device, total_in.max(4));
            let b_in_off = d.new_buffer_with_bytes(
                ctx.device,
                in_offsets.as_ptr() as *const c_void,
                n_blocks * std::mem::size_of::<u32>(),
            );
            let b_in_len = d.new_buffer_with_bytes(
                ctx.device,
                in_lens.as_ptr() as *const c_void,
                n_blocks * std::mem::size_of::<u32>(),
            );
            let b_out = d.new_buffer_with_length(ctx.device, total_out_cap.max(4));
            let b_out_off = d.new_buffer_with_bytes(
                ctx.device,
                out_offsets.as_ptr() as *const c_void,
                n_blocks * std::mem::size_of::<u32>(),
            );
            let b_out_len =
                d.new_buffer_with_length(ctx.device, n_blocks * std::mem::size_of::<u32>());

            if b_in.is_null()
                || b_in_off.is_null()
                || b_in_len.is_null()
                || b_out.is_null()
                || b_out_off.is_null()
                || b_out_len.is_null()
            {
                d.release(b_in);
                d.release(b_in_off);
                d.release(b_in_len);
                d.release(b_out);
                d.release(b_out_off);
                d.release(b_out_len);
                return None;
            }

            // Copy input blocks directly into zero-copy MTLStorageModeShared buffer.
            let in_ptr = d.msg0_id(b_in, d.sel(b"contents\0")) as *mut u8;
            if !in_ptr.is_null() {
                for (i, blk) in blocks.iter().enumerate() {
                    if !blk.is_empty() {
                        ptr::copy_nonoverlapping(
                            blk.as_ptr(),
                            in_ptr.add(in_offsets[i] as usize),
                            blk.len(),
                        );
                    }
                }
            }

            let cmd_buf = d.msg0_id(ctx.queue, d.sel(b"commandBuffer\0"));
            let encoder = d.msg0_id(cmd_buf, d.sel(b"computeCommandEncoder\0"));
            if cmd_buf.is_null() || encoder.is_null() {
                d.release(b_in);
                d.release(b_in_off);
                d.release(b_in_len);
                d.release(b_out);
                d.release(b_out_off);
                d.release(b_out_len);
                return None;
            }

            d.msg1_void(
                encoder,
                d.sel(b"setComputePipelineState:\0"),
                ctx.compress_blocks_pso,
            );
            d.set_buffer(encoder, b_in, 0);
            d.set_buffer(encoder, b_in_off, 1);
            d.set_buffer(encoder, b_in_len, 2);
            d.set_buffer(encoder, b_out, 3);
            d.set_buffer(encoder, b_out_off, 4);
            d.set_buffer(encoder, b_out_len, 5);
            d.set_bytes(
                encoder,
                &n_blocks_u32 as *const u32 as *const c_void,
                std::mem::size_of::<u32>(),
                6,
            );

            // 4 independent blocks per 32-thread SIMDgroup (8 lanes x 2 symbols/lane).
            d.dispatch_threadgroups(
                encoder,
                MTLSize {
                    width: n_blocks.div_ceil(4),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );

            d.msg0_void(encoder, d.sel(b"endEncoding\0"));
            d.msg0_void(cmd_buf, d.sel(b"commit\0"));
            d.msg0_void(cmd_buf, d.sel(b"waitUntilCompleted\0"));

            let out_ptr = d.msg0_id(b_out, d.sel(b"contents\0")) as *const u8;
            let len_ptr = d.msg0_id(b_out_len, d.sel(b"contents\0")) as *const u32;

            let result = if out_ptr.is_null() || len_ptr.is_null() {
                None
            } else {
                let lens = std::slice::from_raw_parts(len_ptr, n_blocks);
                let mut out_vecs = Vec::with_capacity(n_blocks);
                for i in 0..n_blocks {
                    let clen = lens[i] as usize;
                    let off = out_offsets[i] as usize;
                    if clen == 0 {
                        out_vecs.push(Vec::new());
                    } else {
                        out_vecs.push(std::slice::from_raw_parts(out_ptr.add(off), clen).to_vec());
                    }
                }
                Some(out_vecs)
            };

            d.release(b_in);
            d.release(b_in_off);
            d.release(b_in_len);
            d.release(b_out);
            d.release(b_out_off);
            d.release(b_out_len);
            result
        }
    }

    /// Batched multi-block GPU decompression on Apple Metal (1 SIMDgroup per block).
    pub fn decompress_blocks_gpu(payloads: &[(&[u8], usize)]) -> Option<Vec<Vec<u8>>> {
        if payloads.is_empty() {
            return Some(Vec::new());
        }
        let ctx = get_context().ok()?;
        let d = ctx.d;
        let _pool = AutoreleasePool::new(d);

        let n_blocks = payloads.len();
        let n_blocks_u32 = u32::try_from(n_blocks).ok()?;

        let mut in_offsets = Vec::with_capacity(n_blocks);
        let mut in_lens = Vec::with_capacity(n_blocks);
        let mut out_offsets = Vec::with_capacity(n_blocks);
        let mut out_lens = Vec::with_capacity(n_blocks);
        let mut total_in: usize = 0;
        let mut total_out: usize = 0;

        for &(comp, orig_len) in payloads {
            if orig_len > 0 && comp.len() < 4 {
                return None;
            }
            in_offsets.push(u32::try_from(total_in).ok()?);
            in_lens.push(u32::try_from(comp.len()).ok()?);
            total_in = total_in.checked_add(comp.len())?;

            out_offsets.push(u32::try_from(total_out).ok()?);
            out_lens.push(u32::try_from(orig_len).ok()?);
            total_out = total_out.checked_add(orig_len)?;
        }

        unsafe {
            let b_in = d.new_buffer_with_length(ctx.device, total_in.max(4));
            let b_in_off = d.new_buffer_with_bytes(
                ctx.device,
                in_offsets.as_ptr() as *const c_void,
                n_blocks * std::mem::size_of::<u32>(),
            );
            let b_in_len = d.new_buffer_with_bytes(
                ctx.device,
                in_lens.as_ptr() as *const c_void,
                n_blocks * std::mem::size_of::<u32>(),
            );
            let b_out = d.new_buffer_with_length(ctx.device, total_out.max(4));
            let b_out_off = d.new_buffer_with_bytes(
                ctx.device,
                out_offsets.as_ptr() as *const c_void,
                n_blocks * std::mem::size_of::<u32>(),
            );
            let b_out_len = d.new_buffer_with_bytes(
                ctx.device,
                out_lens.as_ptr() as *const c_void,
                n_blocks * std::mem::size_of::<u32>(),
            );

            if b_in.is_null()
                || b_in_off.is_null()
                || b_in_len.is_null()
                || b_out.is_null()
                || b_out_off.is_null()
                || b_out_len.is_null()
            {
                d.release(b_in);
                d.release(b_in_off);
                d.release(b_in_len);
                d.release(b_out);
                d.release(b_out_off);
                d.release(b_out_len);
                return None;
            }

            let in_ptr = d.msg0_id(b_in, d.sel(b"contents\0")) as *mut u8;
            if !in_ptr.is_null() {
                for (i, &(comp, _)) in payloads.iter().enumerate() {
                    if !comp.is_empty() {
                        ptr::copy_nonoverlapping(
                            comp.as_ptr(),
                            in_ptr.add(in_offsets[i] as usize),
                            comp.len(),
                        );
                    }
                }
            }

            let cmd_buf = d.msg0_id(ctx.queue, d.sel(b"commandBuffer\0"));
            let encoder = d.msg0_id(cmd_buf, d.sel(b"computeCommandEncoder\0"));
            if cmd_buf.is_null() || encoder.is_null() {
                d.release(b_in);
                d.release(b_in_off);
                d.release(b_in_len);
                d.release(b_out);
                d.release(b_out_off);
                d.release(b_out_len);
                return None;
            }

            d.msg1_void(
                encoder,
                d.sel(b"setComputePipelineState:\0"),
                ctx.decompress_blocks_pso,
            );
            d.set_buffer(encoder, b_in, 0);
            d.set_buffer(encoder, b_in_off, 1);
            d.set_buffer(encoder, b_in_len, 2);
            d.set_buffer(encoder, b_out, 3);
            d.set_buffer(encoder, b_out_off, 4);
            d.set_buffer(encoder, b_out_len, 5);
            d.set_bytes(
                encoder,
                &n_blocks_u32 as *const u32 as *const c_void,
                std::mem::size_of::<u32>(),
                6,
            );

            // 4 independent blocks per 32-thread SIMDgroup (8 lanes x 2 symbols/lane).
            d.dispatch_threadgroups(
                encoder,
                MTLSize {
                    width: n_blocks.div_ceil(4),
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: 32,
                    height: 1,
                    depth: 1,
                },
            );

            d.msg0_void(encoder, d.sel(b"endEncoding\0"));
            d.msg0_void(cmd_buf, d.sel(b"commit\0"));
            d.msg0_void(cmd_buf, d.sel(b"waitUntilCompleted\0"));

            let out_ptr = d.msg0_id(b_out, d.sel(b"contents\0")) as *const u8;
            let result = if out_ptr.is_null() {
                None
            } else {
                let mut out_vecs = Vec::with_capacity(n_blocks);
                for (i, &(_, orig_len)) in payloads.iter().enumerate() {
                    let off = out_offsets[i] as usize;
                    if orig_len == 0 {
                        out_vecs.push(Vec::new());
                    } else {
                        out_vecs
                            .push(std::slice::from_raw_parts(out_ptr.add(off), orig_len).to_vec());
                    }
                }
                Some(out_vecs)
            };

            d.release(b_in);
            d.release(b_in_off);
            d.release(b_in_len);
            d.release(b_out);
            d.release(b_out_off);
            d.release(b_out_len);
            result
        }
    }
}

#[cfg(not(all(target_os = "macos", feature = "metal", not(feature = "cpu-only"))))]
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

    pub fn selftest() -> Result<String, String> {
        Err("Metal backend is not enabled on this build/platform".to_string())
    }
}

pub use imp::{
    backbone_warmup_batch, compress_blocks_gpu, decompress_blocks_gpu, device_info, is_available,
    selftest,
};
