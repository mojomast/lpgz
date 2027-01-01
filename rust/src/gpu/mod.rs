//! Cross-platform GPU acceleration layer for NeonFW-SLM v2.
//!
//! Backends:
//! - Apple Metal (`metal.rs` + `shaders/neon_fw.metal`) — macOS, zero-dependency ObjC FFI
//! - NVIDIA CUDA (`cuda.rs` + `shaders/neon_fw.cu`) — Linux/Windows, zero-dependency dlopen/LoadLibraryA
//! - AMD ROCm/HIP (`rocm.rs` + `shaders/neon_fw.hip`) — Linux/Windows, zero-dependency dlopen/LoadLibraryA
//! - CPU-only fallback (`Backend::CpuOnly`) — always available everywhere.

pub mod cuda;
pub mod metal;
pub mod rocm;

/// Requested or resolved compute backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    Auto,
    CpuOnly,
    Metal,
    Cuda,
    Rocm,
}

impl Backend {
    /// Parse a CLI flag string into a `Backend`.
    ///
    /// Accepted values (case-insensitive):
    /// `"auto"`, `"cpu"`, `"cpu-only"`, `"none"`, `"metal"`, `"cuda"`, `"rocm"`.
    pub fn from_str_flag(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Backend::Auto),
            "cpu" | "cpu-only" | "none" => Ok(Backend::CpuOnly),
            "metal" => Ok(Backend::Metal),
            "cuda" => Ok(Backend::Cuda),
            "rocm" => Ok(Backend::Rocm),
            other => Err(format!(
                "unknown backend '{}': expected one of auto, cpu, cpu-only, none, metal, cuda, rocm",
                other
            )),
        }
    }
}

/// Detect and resolve the active compute backend at runtime.
///
/// - If compiled with `feature = "cpu-only"` or `requested == Backend::CpuOnly`,
///   always returns `Backend::CpuOnly`.
/// - Otherwise probes the requested backend (or all enabled backends for `Backend::Auto`)
///   and falls back gracefully to `Backend::CpuOnly` if no compatible GPU/driver is present.
pub fn detect_backend(requested: Backend) -> Backend {
    if cfg!(feature = "cpu-only") || requested == Backend::CpuOnly {
        return Backend::CpuOnly;
    }

    match requested {
        Backend::CpuOnly => Backend::CpuOnly,
        Backend::Metal => {
            if metal::is_available() {
                Backend::Metal
            } else {
                Backend::CpuOnly
            }
        }
        Backend::Cuda => {
            if cuda::is_available() {
                Backend::Cuda
            } else {
                Backend::CpuOnly
            }
        }
        Backend::Rocm => {
            if rocm::is_available() {
                Backend::Rocm
            } else {
                Backend::CpuOnly
            }
        }
        Backend::Auto => {
            // Avoid eager Metal/XPC initialization on macOS startup (~50ms penalty on CLI calls).
            // Metal is lazily dlopen'd when Backend::Metal, gpu_device_info(Backend::Metal),
            // or metal_selftest() is explicitly invoked.
            if cfg!(target_os = "macos") {
                Backend::CpuOnly
            } else if cuda::is_available() {
                Backend::Cuda
            } else if rocm::is_available() {
                Backend::Rocm
            } else {
                Backend::CpuOnly
            }
        }
    }
}

/// Human-readable canonical name for a `Backend`.
pub fn backend_name(b: Backend) -> &'static str {
    match b {
        Backend::Auto => "auto",
        Backend::CpuOnly => "cpu-only",
        Backend::Metal => "metal",
        Backend::Cuda => "cuda",
        Backend::Rocm => "rocm",
    }
}

/// Query the live GPU device name for the given backend, if available.
pub fn gpu_device_info(b: Backend) -> Option<String> {
    let resolved = match b {
        Backend::Auto => detect_backend(Backend::Auto),
        other => other,
    };
    if cfg!(feature = "cpu-only") {
        return None;
    }
    match resolved {
        Backend::Metal => metal::device_info(),
        Backend::Cuda => cuda::device_info(),
        Backend::Rocm => rocm::device_info(),
        Backend::Auto | Backend::CpuOnly => None,
    }
}

/// Optional batched GPU compute helper for pretrained NeonBackbone hidden-layer warmup.
///
/// - `model_fe`: 5 concatenated `[256][32]` IEEE-754 FP16 (`u16`) pre-fused embedding tables
///   (`fe1`, `fe2`, `fe3`, `fe4`, `fed`, total `40_960` elements).
/// - `contexts`: packed 4-byte lag contexts `p1 | (p2 << 8) | (p3 << 16) | (p4 << 24)`.
///
/// Returns `Some(Vec<[f32; 32]>)` when executed on an active GPU backend, or `None`
/// to signal the caller to use the CPU SIMD path.
pub fn gpu_backbone_warmup_batch(
    backend: Backend,
    model_fe: &[u16],
    contexts: &[u32],
) -> Option<Vec<[f32; 32]>> {
    let resolved = detect_backend(backend);
    match resolved {
        Backend::Metal => metal::backbone_warmup_batch(model_fe, contexts),
        Backend::Cuda => cuda::backbone_warmup_batch(model_fe, contexts),
        Backend::Rocm => rocm::backbone_warmup_batch(model_fe, contexts),
        Backend::Auto | Backend::CpuOnly => None,
    }
}

/// Batched multi-block GPU compression (1 SIMDgroup / warp per independent block).
///
/// Each block is compressed independently using a 3-layer INT8 fast-weight neural
/// nibble predictor with parallel 16-lane softmax/prefix-sum/SGD and chunked rANS.
/// Returns `Some(Vec<Vec<u8>>)` when executed on an active GPU backend, or `None`
/// to signal CPU fallback.
pub fn try_compress_blocks_gpu(backend: Backend, blocks: &[&[u8]]) -> Option<Vec<Vec<u8>>> {
    if cfg!(feature = "cpu-only") || backend == Backend::CpuOnly {
        return None;
    }
    let resolved = match backend {
        Backend::Auto => detect_backend(Backend::Auto),
        other => detect_backend(other),
    };
    match resolved {
        Backend::Metal => metal::compress_blocks_gpu(blocks),
        Backend::Cuda => cuda::compress_blocks_gpu(blocks),
        Backend::Rocm => rocm::compress_blocks_gpu(blocks),
        Backend::Auto | Backend::CpuOnly => None,
    }
}

/// Batched multi-block GPU decompression (1 SIMDgroup / warp per independent block).
///
/// Each entry in `payloads` is `(compressed_bytes, expected_uncompressed_len)`.
/// Returns `Some(Vec<Vec<u8>>)` when executed on an active GPU backend, or `None`
/// to signal CPU fallback.
pub fn try_decompress_blocks_gpu(
    backend: Backend,
    payloads: &[(&[u8], usize)],
) -> Option<Vec<Vec<u8>>> {
    if cfg!(feature = "cpu-only") || backend == Backend::CpuOnly {
        return None;
    }
    let resolved = match backend {
        Backend::Auto => detect_backend(Backend::Auto),
        other => detect_backend(other),
    };
    match resolved {
        Backend::Metal => metal::decompress_blocks_gpu(payloads),
        Backend::Cuda => cuda::decompress_blocks_gpu(payloads),
        Backend::Rocm => rocm::decompress_blocks_gpu(payloads),
        Backend::Auto | Backend::CpuOnly => None,
    }
}

/// Run a live Metal GPU compute dispatch self-test on macOS.
///
/// Compiles `shaders/neon_fw.metal` at runtime, dispatches both `neon_fw_backbone_batch`
/// and `neon_fw_block_predict` on the Apple GPU, and verifies exact numerical agreement
/// against CPU reference computations.
pub fn metal_selftest() -> Result<String, String> {
    metal::selftest()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_backend_flags() {
        assert_eq!(Backend::from_str_flag("auto").unwrap(), Backend::Auto);
        assert_eq!(Backend::from_str_flag("cpu").unwrap(), Backend::CpuOnly);
        assert_eq!(Backend::from_str_flag("cpu-only").unwrap(), Backend::CpuOnly);
        assert_eq!(Backend::from_str_flag("none").unwrap(), Backend::CpuOnly);
        assert_eq!(Backend::from_str_flag("metal").unwrap(), Backend::Metal);
        assert_eq!(Backend::from_str_flag("cuda").unwrap(), Backend::Cuda);
        assert_eq!(Backend::from_str_flag("rocm").unwrap(), Backend::Rocm);
        assert_eq!(Backend::from_str_flag("  METAL ").unwrap(), Backend::Metal);
        assert!(Backend::from_str_flag("vulkan").is_err());
    }

    #[test]
    fn cpu_only_always_resolves_to_cpu() {
        assert_eq!(detect_backend(Backend::CpuOnly), Backend::CpuOnly);
        assert_eq!(gpu_device_info(Backend::CpuOnly), None);
        assert_eq!(backend_name(Backend::CpuOnly), "cpu-only");
        assert_eq!(try_compress_blocks_gpu(Backend::CpuOnly, &[b"hello"]), None);
        assert_eq!(
            try_decompress_blocks_gpu(Backend::CpuOnly, &[(b"hello", 5)]),
            None
        );
    }

    #[cfg(all(target_os = "macos", feature = "metal", not(feature = "cpu-only")))]
    #[test]
    fn live_metal_gpu_selftest() {
        // Backend::Auto on macOS stays lazy (CpuOnly) to avoid startup XPC overhead.
        assert_eq!(detect_backend(Backend::Auto), Backend::CpuOnly);
        // Explicit Backend::Metal dynamically dlopens Metal.framework and verifies live GPU.
        assert_eq!(detect_backend(Backend::Metal), Backend::Metal);
        let dev = gpu_device_info(Backend::Metal).expect("expected live Apple GPU");
        assert!(!dev.is_empty());
        let report = metal_selftest().expect("Metal GPU self-test should pass");
        assert!(report.contains(&dev));
    }

    #[cfg(all(target_os = "macos", feature = "metal", not(feature = "cpu-only")))]
    #[test]
    fn live_metal_gpu_block_batch_bench() {
        use std::path::Path;
        use std::time::Instant;

        let dev = gpu_device_info(Backend::Metal).expect("expected live Apple GPU");

        let corpus_path = Path::new("bench/corpus/large_mixed.bin");
        let (label, src): (&str, Vec<u8>) = if let Ok(data) = std::fs::read(corpus_path) {
            ("bench/corpus/large_mixed.bin", data)
        } else {
            // 4 MiB deterministic synthetic mixed buffer fallback.
            let mut buf = Vec::with_capacity(4 * 1024 * 1024);
            let phrase = b"{\"ts\":1700000000,\"node\":\"m6-gpu\",\"status\":\"ok\",\"val\":42}\n";
            while buf.len() < 4 * 1024 * 1024 {
                let rem = (4 * 1024 * 1024) - buf.len();
                let take = rem.min(phrase.len());
                buf.extend_from_slice(&phrase[..take]);
            }
            ("synthetic-4MiB", buf)
        };

        let orig_bytes = src.len();
        let orig_mb = (orig_bytes as f64) / (1024.0 * 1024.0);

        // Warm up shader compilation + PSO cache once before timing.
        let warm = try_compress_blocks_gpu(Backend::Metal, &[&src[..orig_bytes.min(4096)]])
            .expect("Metal warmup compress failed");
        let warm_dec =
            try_decompress_blocks_gpu(Backend::Metal, &[(&warm[0], orig_bytes.min(4096))])
                .expect("Metal warmup decompress failed");
        assert_eq!(warm_dec[0].as_slice(), &src[..orig_bytes.min(4096)]);

        for &block_sz in &[8192usize, 16384usize] {
            let blocks: Vec<&[u8]> = src.chunks(block_sz).collect();
            let n_blocks = blocks.len();

            // Timed GPU batch compression.
            let t0 = Instant::now();
            let comp_blocks =
                try_compress_blocks_gpu(Backend::Metal, &blocks).expect("Metal GPU compress failed");
            let enc_secs = t0.elapsed().as_secs_f64();

            assert_eq!(comp_blocks.len(), n_blocks);
            let comp_bytes: usize = comp_blocks.iter().map(|b| b.len()).sum();

            let payloads: Vec<(&[u8], usize)> = comp_blocks
                .iter()
                .zip(blocks.iter())
                .map(|(c, orig)| (c.as_slice(), orig.len()))
                .collect();

            // Timed GPU batch decompression.
            let t1 = Instant::now();
            let dec_blocks = try_decompress_blocks_gpu(Backend::Metal, &payloads)
                .expect("Metal GPU decompress failed");
            let dec_secs = t1.elapsed().as_secs_f64();

            assert_eq!(dec_blocks.len(), n_blocks);
            let mut dst = Vec::with_capacity(orig_bytes);
            for (i, (orig, dec)) in blocks.iter().zip(dec_blocks.iter()).enumerate() {
                if dec.as_slice() != *orig {
                    let pos = dec.iter().zip(orig.iter()).position(|(a, b)| a != b).unwrap_or(0);
                    panic!(
                        "bit-exact mismatch in GPU block {} (block_sz={}, len={}, comp_len={}) at byte {} (chunk {}, step {}): got {:?}, expected {:?}",
                        i,
                        block_sz,
                        orig.len(),
                        comp_blocks[i].len(),
                        pos,
                        pos / 256,
                        pos % 256,
                        &dec[pos..orig.len().min(pos + 16)],
                        &orig[pos..orig.len().min(pos + 16)]
                    );
                }
                dst.extend_from_slice(dec);
            }
            assert_eq!(dst, src, "100% bit-exact GPU round-trip failed");

            let ratio_pct = (comp_bytes as f64) * 100.0 / (orig_bytes as f64);
            let enc_mb_s = orig_mb / enc_secs;
            let dec_mb_s = orig_mb / dec_secs;

            println!(
                "[Metal GPU SRAM] device={} | input={} ({:.2} MiB, {} x {}KiB blocks) | comp={} B ({:.2}%) | enc={:.2} MB/s ({:.1} ms) | dec={:.2} MB/s ({:.1} ms) | bit-exact=OK",
                dev,
                label,
                orig_mb,
                n_blocks,
                block_sz / 1024,
                comp_bytes,
                ratio_pct,
                enc_mb_s,
                enc_secs * 1000.0,
                dec_mb_s,
                dec_secs * 1000.0
            );
        }
    }
}
