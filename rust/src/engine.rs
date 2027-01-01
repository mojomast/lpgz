//! NeonFW-SLM v2 core compression/decompression engine and LPZF frame codec.
//!
//! Level-adaptive INT8 fast-weight neural layers:
//! - Tier 0 (Fast, levels 1..=3): 3 L1/L2-resident layers (O1, O2, O4, ~132 KiB/worker)
//! - Tier 1 (Balanced, levels 4..=9): 5 layers (O1, O2, O4, O7, S3, ~340 KiB/worker)
//! - Tier 2 (Max-Ratio, levels 10..=19): 5 layers + deeper backbone warm-up & denser SGD
//!
//! Plus pretrained NSLM0001 backbone warm-up, online-SGD neural gate,
//! epoch-invalidated L1 Neural CDF Cache, and 4-way branchless division-free rANS.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::gpu::Backend;
use crate::model::{Model, NeuralBackbone};
use crate::simd;

pub const BLOCK_SIZE_MIN: usize = 32768;
pub const BLOCK_SIZE: usize = 65536;
pub const BLOCK_SIZE_MED: usize = 131072;
pub const BLOCK_SIZE_LARGE: usize = 262144;
pub const SC_STEPS: usize = 4096;

/// Core-saturating block size chosen from uncompressed input length and thread count.
///
/// For `orig_size <= 64 KiB`, uses 64 KiB (single block). For larger inputs, picks a
/// power-of-2 block size in `[32 KiB, 128 KiB]` targeting `>= 2 * threads` blocks so
/// all CPU cores stay saturated on medium-sized payloads (e.g. 256 KiB..4 MiB).
#[inline]
pub fn block_size_for_len(orig_size: usize, threads: usize) -> usize {
    if orig_size <= BLOCK_SIZE {
        return BLOCK_SIZE;
    }
    let eff_threads = if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    } else {
        threads
    }
    .max(1);
    let target_blocks = eff_threads.saturating_mul(2);
    let mut bs = BLOCK_SIZE_MED; // 128 KiB
    while bs > BLOCK_SIZE_MIN && orig_size.div_ceil(bs) < target_blocks {
        bs >>= 1;
    }
    bs
}

/// Legacy deterministic block size (used only when decoding old `flags == 0` frames).
#[inline]
pub(crate) const fn legacy_block_size_for_len(orig_size: usize) -> usize {
    if orig_size >= 1024 * 1024 {
        BLOCK_SIZE_LARGE
    } else if orig_size >= 512 * 1024 {
        BLOCK_SIZE_MED
    } else {
        BLOCK_SIZE
    }
}

/// Encodes a power-of-2 block size into a 4-bit LPZF header code (`1..=4`).
#[inline]
pub(crate) fn block_size_to_code(bs: usize) -> u8 {
    match bs {
        BLOCK_SIZE_MIN => 1,
        BLOCK_SIZE => 2,
        BLOCK_SIZE_MED => 3,
        BLOCK_SIZE_LARGE => 4,
        _ => 2,
    }
}

/// Decodes a 4-bit LPZF header block size code (`1..=4`).
#[inline]
pub(crate) fn block_size_from_code(code: u8) -> Option<usize> {
    match code {
        1 => Some(BLOCK_SIZE_MIN),
        2 => Some(BLOCK_SIZE),
        3 => Some(BLOCK_SIZE_MED),
        4 => Some(BLOCK_SIZE_LARGE),
        _ => None,
    }
}

/// Infers the power-of-2 block size from `(orig_size, n_blocks)` for LPGZ containers.
///
/// For `n_blocks == 1`, returns `orig_size` (single block). For `n_blocks >= 2`,
/// `ceil(orig_size / bs) == n_blocks` has at most one solution among `{32K, 64K, 128K, 256K}`.
#[inline]
pub(crate) fn infer_block_size(orig_size: usize, n_blocks: usize) -> Option<usize> {
    if n_blocks == 0 {
        return if orig_size == 0 { Some(BLOCK_SIZE) } else { None };
    }
    if n_blocks == 1 {
        return Some(orig_size.max(1));
    }
    for bs in [BLOCK_SIZE_MIN, BLOCK_SIZE, BLOCK_SIZE_MED, BLOCK_SIZE_LARGE] {
        if orig_size.div_ceil(bs) == n_blocks {
            return Some(bs);
        }
    }
    None
}

pub const PREC: u32 = 12;
pub const TFREQ: u32 = 1 << PREC;

const RANS_L: u32 = 1 << 16;
const N_FW: usize = 5;
const N_FW_FAST: usize = 3;
const N_HEADS: usize = N_FW + 1;

// 5-layer Balanced / Max-Ratio table sizes (~340 KiB)
const HI0_SZ: usize = 256;
const HI1_SZ: usize = 2048;
const HI2_SZ: usize = 4096;
const HI3_SZ: usize = 2048;
const HI4_SZ: usize = 512;
const LO0_SZ: usize = 4096;
const LO1_SZ: usize = 2048;
const LO2_SZ: usize = 4096;
const LO3_SZ: usize = 2048;
const LO4_SZ: usize = 512;

const HI1_MASK: usize = HI1_SZ - 1;
const HI2_MASK: usize = HI2_SZ - 1;
const HI3_MASK: usize = HI3_SZ - 1;
const HI4_MASK: usize = HI4_SZ - 1;
const LO1_MASK: usize = LO1_SZ - 1;
const LO2_MASK: usize = LO2_SZ - 1;
const LO3_MASK: usize = LO3_SZ - 1;
const LO4_MASK: usize = LO4_SZ - 1;

// 3-layer Fast L1/L2-resident table sizes (~132 KiB)
const FAST_HI0_SZ: usize = 256;
const FAST_HI1_SZ: usize = 1024;
const FAST_HI2_SZ: usize = 2048;
const FAST_LO0_SZ: usize = 2048;
const FAST_LO1_SZ: usize = 1024;
const FAST_LO2_SZ: usize = 2048;

const FAST_HI1_MASK: usize = FAST_HI1_SZ - 1;
const FAST_HI2_MASK: usize = FAST_HI2_SZ - 1;
const FAST_LO0_MASK: usize = FAST_LO0_SZ - 1;
const FAST_LO1_MASK: usize = FAST_LO1_SZ - 1;
const FAST_LO2_MASK: usize = FAST_LO2_SZ - 1;

const LR_FW_INT: [i16; N_FW] = [16, 22, 28, 32, 24];
const LR_BIAS_Q8: i16 = 2;
const LR_GATE: f32 = 0.012;
const WD_GATE: f32 = 0.001;
const L1_GATE: f32 = 0.003;

const FAST_SKIP_THRESH: u32 = 3650;
const FAST_BB_WARMUP: usize = 64;
const BALANCED_SKIP_THRESH: u32 = 3880;
const BALANCED_BB_WARMUP: usize = 128;
const MAXRATIO_SKIP_THRESH: u32 = 4040;
const MAXRATIO_BB_WARMUP: usize = 256;

const CDF_CACHE_SIZE: usize = 256;
const CDF_CACHE_HALF: usize = 128;
const CDF_CACHE_MASK: usize = CDF_CACHE_HALF - 1;

pub(crate) const LPZF_MAGIC: &[u8; 4] = b"LPZF";
pub(crate) const LPZF_HEADER_LEN: usize = 24;

/// Level-adaptive neural tier encoded in LPZF/LPGZ header flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum NeuralTier {
    /// Levels 1..=3: 3-layer L1/L2-resident (~132 KiB/worker), SKIP_THRESH=3650, BB_WARMUP=64.
    Fast = 0,
    /// Levels 4..=9: 5-layer (~340 KiB/worker), SKIP_THRESH=3880, BB_WARMUP=128.
    Balanced = 1,
    /// Levels 10..=19: 5-layer (~340 KiB/worker), SKIP_THRESH=4040, BB_WARMUP=256.
    MaxRatio = 2,
}

impl NeuralTier {
    #[inline]
    pub(crate) fn from_level(level: i32) -> Self {
        if level <= 3 {
            Self::Fast
        } else if level <= 9 {
            Self::Balanced
        } else {
            Self::MaxRatio
        }
    }

    #[inline]
    pub(crate) fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Fast),
            1 => Ok(Self::Balanced),
            2 => Ok(Self::MaxRatio),
            _ => Err(format!("unsupported neural tier: {v}")),
        }
    }
}

/* ============================== Compile-Time Tables ============================== */

const CRC32_TABLE: [u32; 256] = {
    let mut tbl = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        tbl[i] = c;
        i += 1;
    }
    tbl
};

const RANS_RCP64: [u64; (TFREQ as usize) + 1] = {
    let mut tbl = [0u64; (TFREQ as usize) + 1];
    let mut d = 2usize;
    while d <= TFREQ as usize {
        let num: u128 = (1u128 << 64) + ((d as u128) - 1);
        tbl[d] = (num / (d as u128)) as u64;
        d += 1;
    }
    tbl
};

const CRC32_TABLES: [[u32; 256]; 4] = {
    let mut tbl = [[0u32; 256]; 4];
    let mut i = 0usize;
    while i < 256 {
        tbl[0][i] = CRC32_TABLE[i];
        i += 1;
    }
    let mut t = 1usize;
    while t < 4 {
        let mut j = 0usize;
        while j < 256 {
            let prev = tbl[t - 1][j];
            tbl[t][j] = tbl[0][(prev & 0xFF) as usize] ^ (prev >> 8);
            j += 1;
        }
        t += 1;
    }
    tbl
};

#[inline]
fn crc32_slice4_init(mut c: u32, data: &[u8]) -> u32 {
    let mut chunks = data.chunks_exact(4);
    for chunk in &mut chunks {
        let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        c ^= v;
        c = CRC32_TABLES[3][(c & 0xFF) as usize]
            ^ CRC32_TABLES[2][((c >> 8) & 0xFF) as usize]
            ^ CRC32_TABLES[1][((c >> 16) & 0xFF) as usize]
            ^ CRC32_TABLES[0][(c >> 24) as usize];
    }
    for &b in chunks.remainder() {
        c = CRC32_TABLE[((c ^ (b as u32)) & 0xFF) as usize] ^ (c >> 8);
    }
    c
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "pclmulqdq,sse4.1")]
unsafe fn crc32_x86_pclmul(data: &[u8]) -> u32 {
    use std::arch::x86_64::*;

    // Intel PCLMULQDQ 4x128-bit folding requires at least 64 bytes.
    if data.len() < 64 {
        return crc32_slice4_init(0xFFFF_FFFF, data) ^ 0xFFFF_FFFF;
    }

    let mut ptr = data.as_ptr();
    let mut rem = data.len();

    let mut x0 = _mm_loadu_si128(ptr as *const __m128i);
    let mut x1 = _mm_loadu_si128(ptr.add(16) as *const __m128i);
    let mut x2 = _mm_loadu_si128(ptr.add(32) as *const __m128i);
    let mut x3 = _mm_loadu_si128(ptr.add(48) as *const __m128i);
    x0 = _mm_xor_si128(x0, _mm_cvtsi32_si128(0xFFFF_FFFFu32 as i32));
    ptr = ptr.add(64);
    rem -= 64;

    // Fold 4x128-bit (64-byte) blocks in parallel.
    let k1k2 = _mm_set_epi64x(0x0000_0001_c6e4_1596i64, 0x0000_0001_5444_2bd4i64);
    while rem >= 64 {
        let d0 = _mm_loadu_si128(ptr as *const __m128i);
        let d1 = _mm_loadu_si128(ptr.add(16) as *const __m128i);
        let d2 = _mm_loadu_si128(ptr.add(32) as *const __m128i);
        let d3 = _mm_loadu_si128(ptr.add(48) as *const __m128i);

        let t0 = _mm_clmulepi64_si128::<0x11>(x0, k1k2);
        let t1 = _mm_clmulepi64_si128::<0x11>(x1, k1k2);
        let t2 = _mm_clmulepi64_si128::<0x11>(x2, k1k2);
        let t3 = _mm_clmulepi64_si128::<0x11>(x3, k1k2);

        x0 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128::<0x00>(x0, k1k2), t0), d0);
        x1 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128::<0x00>(x1, k1k2), t1), d1);
        x2 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128::<0x00>(x2, k1k2), t2), d2);
        x3 = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128::<0x00>(x3, k1k2), t3), d3);

        ptr = ptr.add(64);
        rem -= 64;
    }

    // Fold 4x128-bit lanes down to 1x128-bit lane.
    let k3k4 = _mm_set_epi64x(0x0000_0000_ccaa_009ei64, 0x0000_0001_7519_97d0i64);
    let fold128 = |a: __m128i, b: __m128i| -> __m128i {
        let lo = _mm_clmulepi64_si128::<0x00>(a, k3k4);
        let hi = _mm_clmulepi64_si128::<0x11>(a, k3k4);
        _mm_xor_si128(_mm_xor_si128(lo, hi), b)
    };
    x1 = fold128(x0, x1);
    x2 = fold128(x1, x2);
    let mut acc = fold128(x2, x3);

    // Fold remaining 16-byte chunks.
    while rem >= 16 {
        let d = _mm_loadu_si128(ptr as *const __m128i);
        acc = fold128(acc, d);
        ptr = ptr.add(16);
        rem -= 16;
    }

    // Fold 128 bits -> 64 bits.
    let mask32 = _mm_set_epi32(0, 0, 0, -1);
    let t0 = _mm_clmulepi64_si128::<0x10>(acc, k3k4);
    let t1 = _mm_srli_si128::<8>(acc);
    let r128 = _mm_xor_si128(t0, t1);

    let k5 = _mm_set_epi64x(0, 0x0000_0001_63cd_6124i64);
    let t2 = _mm_clmulepi64_si128::<0x00>(_mm_and_si128(r128, mask32), k5);
    let r64 = _mm_xor_si128(_mm_srli_si128::<4>(r128), t2);

    // Barrett reduction 64 bits -> 32 bits.
    let mu_poly = _mm_set_epi64x(0x0000_0001_db71_0641i64, 0x0000_0001_f701_1641i64);
    let b0 = _mm_clmulepi64_si128::<0x00>(_mm_and_si128(r64, mask32), mu_poly);
    let b1 = _mm_clmulepi64_si128::<0x10>(_mm_and_si128(b0, mask32), mu_poly);
    let reduced = _mm_xor_si128(r64, b1);
    let mut c = _mm_extract_epi32::<1>(reduced) as u32;

    if rem > 0 {
        let tail = std::slice::from_raw_parts(ptr, rem);
        c = crc32_slice4_init(c, tail);
    }
    c ^ 0xFFFF_FFFF
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "crc")]
unsafe fn crc32_aarch64_hw(data: &[u8]) -> u32 {
    use std::arch::aarch64::{__crc32b, __crc32d, __crc32h, __crc32w};
    let mut c = 0xFFFF_FFFFu32;
    let mut ptr = data.as_ptr();
    let mut rem = data.len();
    while rem >= 8 {
        let v = (ptr as *const u64).read_unaligned().to_le();
        c = __crc32d(c, v);
        ptr = ptr.add(8);
        rem -= 8;
    }
    if rem >= 4 {
        let v = (ptr as *const u32).read_unaligned().to_le();
        c = __crc32w(c, v);
        ptr = ptr.add(4);
        rem -= 4;
    }
    if rem >= 2 {
        let v = (ptr as *const u16).read_unaligned().to_le();
        c = __crc32h(c, v);
        ptr = ptr.add(2);
        rem -= 2;
    }
    if rem == 1 {
        c = __crc32b(c, *ptr);
    }
    c ^ 0xFFFF_FFFF
}

/// Computes IEEE 802.3 CRC-32 checksum.
pub fn crc32(data: &[u8]) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("crc") {
            return unsafe { crc32_aarch64_hw(data) };
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if data.len() >= 64
            && std::arch::is_x86_feature_detected!("pclmulqdq")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            return unsafe { crc32_x86_pclmul(data) };
        }
    }
    crc32_slice4_init(0xFFFF_FFFF, data) ^ 0xFFFF_FFFF
}

/* ============================== Backbone Warm-Up Helpers ============================== */

/// Adds scaled f32 backbone logits into Q8 INT16 logits (called only during warm-up steps).
#[inline(always)]
fn add_bb_logits_q8(dst_q8: &mut [i16; 16], src: &[f32; 16], w0: f32) {
    let scale = w0 * 256.0;
    for i in 0..16 {
        let add = (src[i] * scale) as i32;
        let v = (dst_q8[i] as i32 + add).clamp(i16::MIN as i32, i16::MAX as i32);
        dst_q8[i] = v as i16;
    }
}

/// Deterministic tree-reduced dot product of Q12 cross-entropy gradient and f32 backbone logits.
#[inline(always)]
fn dot_grad_f32_q12(probs_q12: &[u16; 16], sym: usize, l: &[f32; 16]) -> f32 {
    let mut prod = [0.0f32; 16];
    for i in 0..16 {
        let gi = (probs_q12[i] as f32) * (1.0 / 4096.0) - if i == sym { 1.0 } else { 0.0 };
        prod[i] = gi * l[i];
    }
    let s0 = (prod[0] + prod[8]) + (prod[4] + prod[12]);
    let s1 = (prod[1] + prod[9]) + (prod[5] + prod[13]);
    let s2 = (prod[2] + prod[10]) + (prod[6] + prod[14]);
    let s3 = (prod[3] + prod[11]) + (prod[7] + prod[15]);
    (s0 + s2) + (s1 + s3)
}

/* ============================== Public Options & Context ============================== */

/// Compression options shared across LPZF frames, LPGZ containers, and C/Zstd APIs.
#[derive(Debug, Clone, Copy)]
pub struct CompressOptions {
    pub level: i32,
    pub threads: usize,
    pub backend: Backend,
    /// Enable the 5 MiB sliding-window copy/match hybridizer (default: true).
    pub hybrid: bool,
}

impl Default for CompressOptions {
    fn default() -> Self {
        Self {
            level: 3,
            threads: 0,
            backend: Backend::Auto,
            hybrid: true,
        }
    }
}

/// Direct-mapped L1-resident Neural CDF cache entry (~48 bytes; 256 entries = 12 KiB/worker).
#[derive(Clone, Copy)]
struct CdfCacheEntry {
    tag: u64,
    cum: [u16; 17],
}

impl CdfCacheEntry {
    const EMPTY: Self = Self {
        tag: 0,
        cum: [0u16; 17],
    };
}

#[inline(always)]
fn bump_epoch(epoch: &mut u32, half_cache: &mut [CdfCacheEntry]) {
    let next = epoch.wrapping_add(1);
    if next == 0 {
        *epoch = 1;
        for e in half_cache.iter_mut() {
            e.tag = 0;
        }
    } else {
        *epoch = next;
    }
}

/// L1/L2-cache-resident INT8 fast-weight neural state.
///
/// Allocates only ~132 KiB for Fast tier (3 layers) and grows lazily to ~340 KiB
/// if Balanced/Max-Ratio (5 layers) is used on the same context.
struct FWState {
    hi0: Box<[[i8; 16]]>,
    hi1: Box<[[i8; 16]]>,
    hi2: Box<[[i8; 16]]>,
    hi3: Box<[[i8; 16]]>,
    hi4: Box<[[i8; 16]]>,
    lo0: Box<[[i8; 16]]>,
    lo1: Box<[[i8; 16]]>,
    lo2: Box<[[i8; 16]]>,
    lo3: Box<[[i8; 16]]>,
    lo4: Box<[[i8; 16]]>,
    w_hi: [f32; N_HEADS],
    w_lo: [f32; N_HEADS],
    bias_hi_q8: [i16; 16],
    bias_lo_q8: [i16; 16],
}

impl FWState {
    fn new_for_tier(tier: NeuralTier) -> Self {
        match tier {
            NeuralTier::Fast => Self {
                hi0: vec![[0i8; 16]; FAST_HI0_SZ].into_boxed_slice(),
                hi1: vec![[0i8; 16]; FAST_HI1_SZ].into_boxed_slice(),
                hi2: vec![[0i8; 16]; FAST_HI2_SZ].into_boxed_slice(),
                hi3: Box::new([]),
                hi4: Box::new([]),
                lo0: vec![[0i8; 16]; FAST_LO0_SZ].into_boxed_slice(),
                lo1: vec![[0i8; 16]; FAST_LO1_SZ].into_boxed_slice(),
                lo2: vec![[0i8; 16]; FAST_LO2_SZ].into_boxed_slice(),
                lo3: Box::new([]),
                lo4: Box::new([]),
                w_hi: [0.35, 0.15, 0.15, 0.15, 0.0, 0.0],
                w_lo: [0.35, 0.15, 0.15, 0.15, 0.0, 0.0],
                bias_hi_q8: [0; 16],
                bias_lo_q8: [0; 16],
            },
            NeuralTier::Balanced | NeuralTier::MaxRatio => Self {
                hi0: vec![[0i8; 16]; HI0_SZ].into_boxed_slice(),
                hi1: vec![[0i8; 16]; HI1_SZ].into_boxed_slice(),
                hi2: vec![[0i8; 16]; HI2_SZ].into_boxed_slice(),
                hi3: vec![[0i8; 16]; HI3_SZ].into_boxed_slice(),
                hi4: vec![[0i8; 16]; HI4_SZ].into_boxed_slice(),
                lo0: vec![[0i8; 16]; LO0_SZ].into_boxed_slice(),
                lo1: vec![[0i8; 16]; LO1_SZ].into_boxed_slice(),
                lo2: vec![[0i8; 16]; LO2_SZ].into_boxed_slice(),
                lo3: vec![[0i8; 16]; LO3_SZ].into_boxed_slice(),
                lo4: vec![[0i8; 16]; LO4_SZ].into_boxed_slice(),
                w_hi: [0.35, 0.10, 0.10, 0.10, 0.10, 0.10],
                w_lo: [0.35, 0.10, 0.10, 0.10, 0.10, 0.10],
                bias_hi_q8: [0; 16],
                bias_lo_q8: [0; 16],
            },
        }
    }

    fn ensure_full(&mut self) {
        if self.hi1.len() < HI1_SZ {
            self.hi1 = vec![[0i8; 16]; HI1_SZ].into_boxed_slice();
        }
        if self.hi2.len() < HI2_SZ {
            self.hi2 = vec![[0i8; 16]; HI2_SZ].into_boxed_slice();
        }
        if self.hi3.len() < HI3_SZ {
            self.hi3 = vec![[0i8; 16]; HI3_SZ].into_boxed_slice();
        }
        if self.hi4.len() < HI4_SZ {
            self.hi4 = vec![[0i8; 16]; HI4_SZ].into_boxed_slice();
        }
        if self.lo0.len() < LO0_SZ {
            self.lo0 = vec![[0i8; 16]; LO0_SZ].into_boxed_slice();
        }
        if self.lo1.len() < LO1_SZ {
            self.lo1 = vec![[0i8; 16]; LO1_SZ].into_boxed_slice();
        }
        if self.lo2.len() < LO2_SZ {
            self.lo2 = vec![[0i8; 16]; LO2_SZ].into_boxed_slice();
        }
        if self.lo3.len() < LO3_SZ {
            self.lo3 = vec![[0i8; 16]; LO3_SZ].into_boxed_slice();
        }
        if self.lo4.len() < LO4_SZ {
            self.lo4 = vec![[0i8; 16]; LO4_SZ].into_boxed_slice();
        }
    }

    fn reset_fast(&mut self) {
        self.hi0[..FAST_HI0_SZ].fill([0; 16]);
        self.hi1[..FAST_HI1_SZ].fill([0; 16]);
        self.hi2[..FAST_HI2_SZ].fill([0; 16]);
        self.lo0[..FAST_LO0_SZ].fill([0; 16]);
        self.lo1[..FAST_LO1_SZ].fill([0; 16]);
        self.lo2[..FAST_LO2_SZ].fill([0; 16]);
        self.bias_hi_q8 = [0; 16];
        self.bias_lo_q8 = [0; 16];
        self.w_hi = [0.35, 0.15, 0.15, 0.15, 0.0, 0.0];
        self.w_lo = [0.35, 0.15, 0.15, 0.15, 0.0, 0.0];
    }

    fn reset_full(&mut self) {
        self.ensure_full();
        self.hi0.fill([0; 16]);
        self.hi1.fill([0; 16]);
        self.hi2.fill([0; 16]);
        self.hi3.fill([0; 16]);
        self.hi4.fill([0; 16]);
        self.lo0.fill([0; 16]);
        self.lo1.fill([0; 16]);
        self.lo2.fill([0; 16]);
        self.lo3.fill([0; 16]);
        self.lo4.fill([0; 16]);
        self.bias_hi_q8 = [0; 16];
        self.bias_lo_q8 = [0; 16];
        self.w_hi = [0.35, 0.10, 0.10, 0.10, 0.10, 0.10];
        self.w_lo = [0.35, 0.10, 0.10, 0.10, 0.10, 0.10];
    }
}

/// Reusable per-thread worker context (FWState + 12 KiB L1 CDF cache + rANS scratch).
pub struct WorkerContext {
    fw: FWState,
    cdf_cache: Box<[CdfCacheEntry; CDF_CACHE_SIZE]>,
    hi_epoch: u32,
    lo_epoch: u32,
    sym_buf: [Box<[u32]>; 4],
    rans_scratch: [Box<[u16]>; 4],
}

// Compile-time check that WorkerContext is Send.
const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<WorkerContext>();
};

impl WorkerContext {
    /// Allocates a new reusable worker context (starts in Fast-tier footprint and grows lazily).
    pub fn new() -> Self {
        Self::new_for_tier(NeuralTier::Fast)
    }

    pub(crate) fn new_for_tier(tier: NeuralTier) -> Self {
        Self {
            fw: FWState::new_for_tier(tier),
            cdf_cache: Box::new([CdfCacheEntry::EMPTY; CDF_CACHE_SIZE]),
            hi_epoch: 1,
            lo_epoch: 1,
            sym_buf: [
                vec![0u32; SC_STEPS * 2].into_boxed_slice(),
                vec![0u32; SC_STEPS * 2].into_boxed_slice(),
                vec![0u32; SC_STEPS * 2].into_boxed_slice(),
                vec![0u32; SC_STEPS * 2].into_boxed_slice(),
            ],
            rans_scratch: [
                vec![0u16; SC_STEPS * 2 + 16].into_boxed_slice(),
                vec![0u16; SC_STEPS * 2 + 16].into_boxed_slice(),
                vec![0u16; SC_STEPS * 2 + 16].into_boxed_slice(),
                vec![0u16; SC_STEPS * 2 + 16].into_boxed_slice(),
            ],
        }
    }
}

impl Default for WorkerContext {
    fn default() -> Self {
        Self::new()
    }
}

/* ============================== Math & Context Helpers ============================== */

#[inline(always)]
fn hash32(mut x: u32) -> u32 {
    x = x.wrapping_mul(0x9e37_79b1);
    x ^ (x >> 16)
}

#[inline(always)]
fn hash64(mut x: u64) -> u32 {
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    (x ^ (x >> 32)) as u32
}

#[inline(always)]
fn relu_w(w: f32) -> f32 {
    if w > 0.0 { w } else { 0.0 }
}

#[inline(always)]
fn quant_gw(w: f32) -> i8 {
    if w <= 0.0 {
        return 0;
    }
    let v = (w * 16.0 + 0.5) as i32;
    v.min(50) as i8
}

#[inline(always)]
fn compute_ctx3(h: u64) -> [u32; N_FW_FAST] {
    [
        (h & 0xFF) as u32,
        hash32((h & 0xFFFF) as u32),
        hash64(h & 0x0000_FFFF_FFFF_FFFF), /* O6 (6-byte context window) */
    ]
}

#[inline(always)]
fn compute_ctx5(h: u64, h_hi: u64) -> [u32; N_FW] {
    let b1 = (h & 0xFF) as u32;
    let b3 = ((h >> 16) & 0xFF) as u32;
    let b6 = ((h >> 40) & 0xFF) as u32;
    let d3 = (b3.wrapping_sub(b6) >> 3) & 0x1F;
    let s3 = (b3 << 5) | d3;
    /* O10 (10-byte exact causal context: last 8 bytes in `h` + bytes 9..10 in `h_hi`) */
    let c10 = h ^ (h_hi & 0xFFFF).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    [
        b1,
        hash32((h & 0xFFFF) as u32),
        hash32((h & 0xFFFF_FFFF) as u32),
        hash64(c10),
        hash32(s3),
    ]
}

#[inline(always)]
fn rans_enc_sym(mut x: u32, cum: u32, freq: u32, buf: &mut [u16], ptr: &mut usize) -> u32 {
    if x >= (freq << 20) {
        *ptr -= 1;
        // SAFETY: rans_scratch has SC_STEPS*2 + 16 entries and each symbol emits at most 1 u16.
        unsafe { *buf.get_unchecked_mut(*ptr) = (x & 0xFFFF) as u16 };
        x >>= 16;
    }
    let q = if freq == 1 {
        x
    } else {
        // SAFETY: freq is in 1..=TFREQ, which is within RANS_RCP64's 0..=TFREQ bounds.
        let rcp = unsafe { *RANS_RCP64.get_unchecked(freq as usize) };
        (((x as u128) * (rcp as u128)) >> 64) as u32
    };
    let r = x - q * freq;
    (q << PREC) + r + cum
}

#[inline(always)]
fn rans_renorm_dec(mut x: u32, pay: &[u8], off: &mut usize, end: usize) -> u32 {
    if x < RANS_L {
        let w = if *off + 2 <= end {
            // SAFETY: caller verified end <= pay.len() before the decode loop.
            let v = unsafe {
                u16::from_le_bytes([*pay.get_unchecked(*off), *pay.get_unchecked(*off + 1)]) as u32
            };
            *off += 2;
            v
        } else {
            0
        };
        x = (x << 16) | w;
    }
    x
}

#[inline]
fn flush_rans_superchunk(ctx: &mut WorkerContext, sc_len: usize, out: &mut Vec<u8>) {
    let mut x = [RANS_L; 4];
    let mut start_idx = [0usize; 4];
    let mut nw = [0u32; 4];
    let mut tot_words = 0usize;

    for s in 0..4 {
        let end = ctx.rans_scratch[s].len();
        let mut p = end;
        let mut xs = RANS_L;
        let sb = &ctx.sym_buf[s];
        for i in (0..sc_len).rev() {
            let (slo, shi) = unsafe { (*sb.get_unchecked(i * 2 + 1), *sb.get_unchecked(i * 2)) };
            xs = rans_enc_sym(xs, slo >> 16, slo & 0xFFFF, &mut ctx.rans_scratch[s], &mut p);
            xs = rans_enc_sym(xs, shi >> 16, shi & 0xFFFF, &mut ctx.rans_scratch[s], &mut p);
        }
        x[s] = xs;
        start_idx[s] = p;
        nw[s] = (end - p) as u32;
        tot_words += nw[s] as usize;
    }

    out.reserve(32 + tot_words * 2 + 8);
    for &w in &nw {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for &xs in &x {
        out.extend_from_slice(&xs.to_le_bytes());
    }
    for s in 0..4 {
        let words = &ctx.rans_scratch[s][start_idx[s]..];
        #[cfg(target_endian = "little")]
        {
            let bytes = unsafe {
                std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 2)
            };
            out.extend_from_slice(bytes);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for &word in words {
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
    }
}

/* ============================== Fast 3-Layer Block Codec ============================== */

fn compress_block_fast(bb: &Model, ctx: &mut WorkerContext, data: &[u8], out: &mut Vec<u8>) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above.
        unsafe { compress_block_fast_avx2(bb, ctx, data, out) };
        return;
    }
    compress_block_fast_impl::<simd::DefaultKernel>(bb, ctx, data, out);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compress_block_fast_avx2(
    bb: &Model,
    ctx: &mut WorkerContext,
    data: &[u8],
    out: &mut Vec<u8>,
) {
    compress_block_fast_impl::<simd::x86::Avx2Kernel>(bb, ctx, data, out);
}

#[inline(always)]
fn compress_block_fast_impl<K: simd::SimdKernel>(
    bb: &Model,
    ctx: &mut WorkerContext,
    data: &[u8],
    out: &mut Vec<u8>,
) {
    ctx.fw.reset_fast();
    bump_epoch(&mut ctx.hi_epoch, &mut ctx.cdf_cache[0..CDF_CACHE_HALF]);
    bump_epoch(
        &mut ctx.lo_epoch,
        &mut ctx.cdf_cache[CDF_CACHE_HALF..CDF_CACHE_SIZE],
    );

    out.clear();
    out.reserve(data.len() / 2 + 4096);

    let n = data.len();
    let l = n / 4;
    let rem = n - l * 4;
    out.push(rem as u8);
    out.extend_from_slice(&data[l * 4..n]);
    if l == 0 {
        return;
    }

    let src: [&[u8]; 4] = [
        &data[0..l],
        &data[l..2 * l],
        &data[2 * l..3 * l],
        &data[3 * l..4 * l],
    ];
    let mut h8 = [0u64; 4];

    let [lr0, lr1, lr2, _, _] = LR_FW_INT;

    let mut ctx3 = [[0u32; N_FW_FAST]; 4];
    let mut bb_h = [[0.0f32; 32]; 4];
    let mut bb_lg_hi = [[0.0f32; 16]; 4];
    let mut bb_lg_lo = [[0.0f32; 16]; 4];
    let mut r_hi = [[[0i8; 16]; N_FW_FAST]; 4];
    let mut r_lo = [[[0i8; 16]; N_FW_FAST]; 4];
    let mut slot_hi = [[0usize; N_FW_FAST]; 4];
    let mut slot_lo = [[0usize; N_FW_FAST]; 4];
    let mut m_q8 = [[0i16; 16]; 4];
    let mut probs_q12 = [[256u16; 16]; 4];
    let mut cum = [[0u16; 17]; 4];

    let mut sc_start = 0usize;
    while sc_start < l {
        let sc_len = (l - sc_start).min(SC_STEPS);

        for j in 0..sc_len {
            let t = sc_start + j;
            let run_bb = t < FAST_BB_WARMUP;
            let upd_gate = (t < 64) || ((t & 7) == 0);
            let use_cache = !run_bb && !upd_gate;

            let mut b = [0u8; 4];
            let mut hi = [0usize; 4];
            let mut lo = [0usize; 4];
            for s in 0..4 {
                let bv = unsafe { *src[s].get_unchecked(t) };
                b[s] = bv;
                hi[s] = (bv >> 4) as usize;
                lo[s] = (bv & 15) as usize;
            }

            let mut ctx3_computed = false;
            let mut bb_h_computed = false;

            /* ---- HIGH NIBBLE ---- */
            let gwh = [
                quant_gw(ctx.fw.w_hi[1]),
                quant_gw(ctx.fw.w_hi[2]),
                quant_gw(ctx.fw.w_hi[3]),
            ];
            let sum_gwh = (gwh[0] as i32) + (gwh[1] as i32) + (gwh[2] as i32);
            let w0_hi = if run_bb { relu_w(ctx.fw.w_hi[0]) } else { 0.0 };
            let active_hi = (sum_gwh > 0) || (w0_hi > 0.0);

            if !active_hi && !upd_gate {
                for s in 0..4 {
                    unsafe {
                        *ctx.sym_buf[s].get_unchecked_mut(j * 2) =
                            (((hi[s] as u32) * 256) << 16) | 256;
                    }
                }
            } else {
                for s in 0..4 {
                    let c = compute_ctx3(h8[s]);
                    ctx3[s] = c;
                    slot_hi[s] = [
                        c[0] as usize,
                        (c[1] as usize) & FAST_HI1_MASK,
                        (c[2] as usize) & FAST_HI2_MASK,
                    ];
                }
                ctx3_computed = true;

                let mut hit = [false; 4];
                let mut freq = [256u32; 4];

                if !active_hi {
                    for s in 0..4 {
                        let [s0, s1, s2] = slot_hi[s];
                        unsafe {
                            r_hi[s] = [
                                *ctx.fw.hi0.get_unchecked(s0),
                                *ctx.fw.hi1.get_unchecked(s1),
                                *ctx.fw.hi2.get_unchecked(s2),
                            ];
                        }
                        if run_bb {
                            let h = h8[s];
                            bb.forward_hi(
                                (h & 0xFF) as usize,
                                ((h >> 8) & 0xFF) as usize,
                                ((h >> 16) & 0xFF) as usize,
                                ((h >> 24) & 0xFF) as usize,
                                &mut bb_h[s],
                                &mut bb_lg_hi[s],
                            );
                        }
                    }
                    if run_bb {
                        bb_h_computed = true;
                    }
                    probs_q12 = [[256u16; 16]; 4];
                    for s in 0..4 {
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2) =
                                (((hi[s] as u32) * 256) << 16) | 256;
                        }
                    }
                } else {
                    if use_cache {
                        let ep = (ctx.hi_epoch as u64) << 32;
                        for s in 0..4 {
                            let [s0, s1, s2] = slot_hi[s];
                            let key = (s0 as u32) | ((s1 as u32) << 8) | ((s2 as u32) << 18);
                            let tag = ep | (key as u64);
                            let cidx = (s0 ^ s1 ^ s2) & CDF_CACHE_MASK;
                            let entry = unsafe { ctx.cdf_cache.get_unchecked_mut(cidx) };
                            if entry.tag == tag {
                                cum[s] = entry.cum;
                                hit[s] = true;
                            } else {
                                let (v0, v1, v2) = unsafe {
                                    (
                                        ctx.fw.hi0.get_unchecked(s0),
                                        ctx.fw.hi1.get_unchecked(s1),
                                        ctx.fw.hi2.get_unchecked(s2),
                                    )
                                };
                                K::mix_fw_3_i8_to_i16(
                                    v0,
                                    v1,
                                    v2,
                                    &gwh,
                                    &ctx.fw.bias_hi_q8,
                                    &mut m_q8[s],
                                );
                                K::softmax_quantize_i16(
                                    &m_q8[s],
                                    &mut probs_q12[s],
                                    &mut cum[s],
                                );
                                entry.tag = tag;
                                entry.cum = cum[s];
                            }
                        }
                    } else {
                        for s in 0..4 {
                            let [s0, s1, s2] = slot_hi[s];
                            let (v0, v1, v2) = unsafe {
                                (
                                    ctx.fw.hi0.get_unchecked(s0),
                                    ctx.fw.hi1.get_unchecked(s1),
                                    ctx.fw.hi2.get_unchecked(s2),
                                )
                            };
                            if upd_gate {
                                r_hi[s] = [*v0, *v1, *v2];
                            }
                            K::mix_fw_3_i8_to_i16(
                                v0,
                                v1,
                                v2,
                                &gwh,
                                &ctx.fw.bias_hi_q8,
                                &mut m_q8[s],
                            );
                            if run_bb {
                                let h = h8[s];
                                bb.forward_hi(
                                    (h & 0xFF) as usize,
                                    ((h >> 8) & 0xFF) as usize,
                                    ((h >> 16) & 0xFF) as usize,
                                    ((h >> 24) & 0xFF) as usize,
                                    &mut bb_h[s],
                                    &mut bb_lg_hi[s],
                                );
                                add_bb_logits_q8(&mut m_q8[s], &bb_lg_hi[s], w0_hi);
                            }
                            K::softmax_quantize_i16(&m_q8[s], &mut probs_q12[s], &mut cum[s]);
                        }
                        if run_bb {
                            bb_h_computed = true;
                        }
                    }

                    for s in 0..4 {
                        let sym = hi[s];
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        freq[s] = f;
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2) = (c << 16) | f;
                        }
                    }
                }

                // Recompute exact pre-update probs_q12[s] only on rare surprise hits needing SGD.
                for s in 0..4 {
                    if hit[s] && freq[s] <= FAST_SKIP_THRESH {
                        let [s0, s1, s2] = slot_hi[s];
                        let (v0, v1, v2) = unsafe {
                            (
                                ctx.fw.hi0.get_unchecked(s0),
                                ctx.fw.hi1.get_unchecked(s1),
                                ctx.fw.hi2.get_unchecked(s2),
                            )
                        };
                        let mut ms_q8 = [0i16; 16];
                        K::mix_fw_3_i8_to_i16(
                            v0,
                            v1,
                            v2,
                            &gwh,
                            &ctx.fw.bias_hi_q8,
                            &mut ms_q8,
                        );
                        let mut dummy_cum = [0u16; 17];
                        K::softmax_quantize_i16(&ms_q8, &mut probs_q12[s], &mut dummy_cum);
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                let mut updated_hi = false;
                for s in 0..4 {
                    if freq[s] <= FAST_SKIP_THRESH || upd_gate {
                        updated_hi = true;
                        let sym = hi[s];
                        if active_hi {
                            K::update_bias_row_int(
                                &mut ctx.fw.bias_hi_q8,
                                &probs_q12[s],
                                sym,
                                LR_BIAS_Q8,
                            );
                        }
                        if upd_gate {
                            if run_bb {
                                let d = dot_grad_f32_q12(&probs_q12[s], sym, &bb_lg_hi[s]);
                                ctx.fw.w_hi[0] = (ctx.fw.w_hi[0] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                            for k in 0..N_FW_FAST {
                                let d = K::dot_grad_i8_int(&probs_q12[s], sym, &r_hi[s][k]);
                                ctx.fw.w_hi[k + 1] = (ctx.fw.w_hi[k + 1] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                        }
                        if freq[s] <= FAST_SKIP_THRESH {
                            unsafe {
                                K::update_i8_row_int(
                                    ctx.fw.hi0.get_unchecked_mut(slot_hi[s][0]),
                                    &probs_q12[s],
                                    sym,
                                    lr0,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi1.get_unchecked_mut(slot_hi[s][1]),
                                    &probs_q12[s],
                                    sym,
                                    lr1,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi2.get_unchecked_mut(slot_hi[s][2]),
                                    &probs_q12[s],
                                    sym,
                                    lr2,
                                );
                            }
                        }
                    }
                }
                if updated_hi {
                    bump_epoch(&mut ctx.hi_epoch, &mut ctx.cdf_cache[0..CDF_CACHE_HALF]);
                }
            }

            /* ---- LOW NIBBLE ---- */
            let gwl = [
                quant_gw(ctx.fw.w_lo[1]),
                quant_gw(ctx.fw.w_lo[2]),
                quant_gw(ctx.fw.w_lo[3]),
            ];
            let sum_gwl = (gwl[0] as i32) + (gwl[1] as i32) + (gwl[2] as i32);
            let w0_lo = if run_bb { relu_w(ctx.fw.w_lo[0]) } else { 0.0 };
            let active_lo = (sum_gwl > 0) || (w0_lo > 0.0);

            if !active_lo && !upd_gate {
                for s in 0..4 {
                    unsafe {
                        *ctx.sym_buf[s].get_unchecked_mut(j * 2 + 1) =
                            (((lo[s] as u32) * 256) << 16) | 256;
                    }
                }
            } else {
                if !ctx3_computed {
                    for s in 0..4 {
                        ctx3[s] = compute_ctx3(h8[s]);
                    }
                }
                if run_bb && !bb_h_computed {
                    let mut dummy = [0.0f32; 16];
                    for s in 0..4 {
                        let h = h8[s];
                        bb.forward_hi(
                            (h & 0xFF) as usize,
                            ((h >> 8) & 0xFF) as usize,
                            ((h >> 16) & 0xFF) as usize,
                            ((h >> 24) & 0xFF) as usize,
                            &mut bb_h[s],
                            &mut dummy,
                        );
                    }
                }

                for s in 0..4 {
                    let hi_mix = (hi[s] as u32).wrapping_mul(0x9e37_79b9);
                    let s0 = (((ctx3[s][0] as usize) << 4) | hi[s]) & FAST_LO0_MASK;
                    let s1 = ((ctx3[s][1] ^ hi_mix) as usize) & FAST_LO1_MASK;
                    let s2 = ((ctx3[s][2] ^ hi_mix) as usize) & FAST_LO2_MASK;
                    slot_lo[s] = [s0, s1, s2];
                }

                let mut hit = [false; 4];
                let mut freq = [256u32; 4];

                if !active_lo {
                    for s in 0..4 {
                        let [s0, s1, s2] = slot_lo[s];
                        unsafe {
                            r_lo[s] = [
                                *ctx.fw.lo0.get_unchecked(s0),
                                *ctx.fw.lo1.get_unchecked(s1),
                                *ctx.fw.lo2.get_unchecked(s2),
                            ];
                        }
                        if run_bb {
                            bb.forward_lo(&bb_h[s], hi[s], &mut bb_lg_lo[s]);
                        }
                    }
                    probs_q12 = [[256u16; 16]; 4];
                    for s in 0..4 {
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2 + 1) =
                                (((lo[s] as u32) * 256) << 16) | 256;
                        }
                    }
                } else {
                    if use_cache {
                        let ep = (ctx.lo_epoch as u64) << 32;
                        for s in 0..4 {
                            let [s0, s1, s2] = slot_lo[s];
                            let key = (s0 as u32) | ((s1 as u32) << 11) | ((s2 as u32) << 21);
                            let tag = ep | (key as u64);
                            let cidx = CDF_CACHE_HALF | ((s0 ^ s1 ^ s2) & CDF_CACHE_MASK);
                            let entry = unsafe { ctx.cdf_cache.get_unchecked_mut(cidx) };
                            if entry.tag == tag {
                                cum[s] = entry.cum;
                                hit[s] = true;
                            } else {
                                let (v0, v1, v2) = unsafe {
                                    (
                                        ctx.fw.lo0.get_unchecked(s0),
                                        ctx.fw.lo1.get_unchecked(s1),
                                        ctx.fw.lo2.get_unchecked(s2),
                                    )
                                };
                                K::mix_fw_3_i8_to_i16(
                                    v0,
                                    v1,
                                    v2,
                                    &gwl,
                                    &ctx.fw.bias_lo_q8,
                                    &mut m_q8[s],
                                );
                                K::softmax_quantize_i16(
                                    &m_q8[s],
                                    &mut probs_q12[s],
                                    &mut cum[s],
                                );
                                entry.tag = tag;
                                entry.cum = cum[s];
                            }
                        }
                    } else {
                        for s in 0..4 {
                            let [s0, s1, s2] = slot_lo[s];
                            let (v0, v1, v2) = unsafe {
                                (
                                    ctx.fw.lo0.get_unchecked(s0),
                                    ctx.fw.lo1.get_unchecked(s1),
                                    ctx.fw.lo2.get_unchecked(s2),
                                )
                            };
                            if upd_gate {
                                r_lo[s] = [*v0, *v1, *v2];
                            }
                            K::mix_fw_3_i8_to_i16(
                                v0,
                                v1,
                                v2,
                                &gwl,
                                &ctx.fw.bias_lo_q8,
                                &mut m_q8[s],
                            );
                            if run_bb {
                                bb.forward_lo(&bb_h[s], hi[s], &mut bb_lg_lo[s]);
                                add_bb_logits_q8(&mut m_q8[s], &bb_lg_lo[s], w0_lo);
                            }
                            K::softmax_quantize_i16(&m_q8[s], &mut probs_q12[s], &mut cum[s]);
                        }
                    }

                    for s in 0..4 {
                        let sym = lo[s];
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        freq[s] = f;
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2 + 1) = (c << 16) | f;
                        }
                    }
                }

                for s in 0..4 {
                    if hit[s] && freq[s] <= FAST_SKIP_THRESH {
                        let [s0, s1, s2] = slot_lo[s];
                        let (v0, v1, v2) = unsafe {
                            (
                                ctx.fw.lo0.get_unchecked(s0),
                                ctx.fw.lo1.get_unchecked(s1),
                                ctx.fw.lo2.get_unchecked(s2),
                            )
                        };
                        let mut ms_q8 = [0i16; 16];
                        K::mix_fw_3_i8_to_i16(
                            v0,
                            v1,
                            v2,
                            &gwl,
                            &ctx.fw.bias_lo_q8,
                            &mut ms_q8,
                        );
                        let mut dummy_cum = [0u16; 17];
                        K::softmax_quantize_i16(&ms_q8, &mut probs_q12[s], &mut dummy_cum);
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                let mut updated_lo = false;
                for s in 0..4 {
                    if freq[s] <= FAST_SKIP_THRESH || upd_gate {
                        updated_lo = true;
                        let sym = lo[s];
                        if active_lo {
                            K::update_bias_row_int(
                                &mut ctx.fw.bias_lo_q8,
                                &probs_q12[s],
                                sym,
                                LR_BIAS_Q8,
                            );
                        }
                        if upd_gate {
                            if run_bb {
                                let d = dot_grad_f32_q12(&probs_q12[s], sym, &bb_lg_lo[s]);
                                ctx.fw.w_lo[0] = (ctx.fw.w_lo[0] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                            for k in 0..N_FW_FAST {
                                let d = K::dot_grad_i8_int(&probs_q12[s], sym, &r_lo[s][k]);
                                ctx.fw.w_lo[k + 1] = (ctx.fw.w_lo[k + 1] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                        }
                        if freq[s] <= FAST_SKIP_THRESH {
                            unsafe {
                                K::update_i8_row_int(
                                    ctx.fw.lo0.get_unchecked_mut(slot_lo[s][0]),
                                    &probs_q12[s],
                                    sym,
                                    lr0,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo1.get_unchecked_mut(slot_lo[s][1]),
                                    &probs_q12[s],
                                    sym,
                                    lr1,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo2.get_unchecked_mut(slot_lo[s][2]),
                                    &probs_q12[s],
                                    sym,
                                    lr2,
                                );
                            }
                        }
                    }
                }
                if updated_lo {
                    bump_epoch(
                        &mut ctx.lo_epoch,
                        &mut ctx.cdf_cache[CDF_CACHE_HALF..CDF_CACHE_SIZE],
                    );
                }
            }

            for s in 0..4 {
                h8[s] = (h8[s] << 8) | (b[s] as u64);
            }
        }

        flush_rans_superchunk(ctx, sc_len, out);
        sc_start += SC_STEPS;
    }

    out.extend_from_slice(&[0u8; 8]);
}

fn decompress_block_fast(
    bb: &Model,
    ctx: &mut WorkerContext,
    pay: &[u8],
    out_len: usize,
    out: &mut [u8],
) -> Result<(), String> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above.
        return unsafe { decompress_block_fast_avx2(bb, ctx, pay, out_len, out) };
    }
    decompress_block_fast_impl::<simd::DefaultKernel>(bb, ctx, pay, out_len, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decompress_block_fast_avx2(
    bb: &Model,
    ctx: &mut WorkerContext,
    pay: &[u8],
    out_len: usize,
    out: &mut [u8],
) -> Result<(), String> {
    decompress_block_fast_impl::<simd::x86::Avx2Kernel>(bb, ctx, pay, out_len, out)
}

#[inline(always)]
fn decompress_block_fast_impl<K: simd::SimdKernel>(
    bb: &Model,
    ctx: &mut WorkerContext,
    pay: &[u8],
    out_len: usize,
    out: &mut [u8],
) -> Result<(), String> {
    if out.len() < out_len {
        return Err("output buffer too small for block".to_string());
    }
    ctx.fw.reset_fast();
    bump_epoch(&mut ctx.hi_epoch, &mut ctx.cdf_cache[0..CDF_CACHE_HALF]);
    bump_epoch(
        &mut ctx.lo_epoch,
        &mut ctx.cdf_cache[CDF_CACHE_HALF..CDF_CACHE_SIZE],
    );

    let l = out_len / 4;
    if pay.is_empty() {
        return Err("truncated block payload".to_string());
    }
    let rem = pay[0] as usize;
    if rem != out_len - l * 4 || 1 + rem > pay.len() {
        return Err("corrupt block remainder header".to_string());
    }
    out[l * 4..l * 4 + rem].copy_from_slice(&pay[1..1 + rem]);
    if l == 0 {
        return Ok(());
    }

    let mut pos = 1 + rem;
    let mut h8 = [0u64; 4];

    let [lr0, lr1, lr2, _, _] = LR_FW_INT;

    let mut ctx3 = [[0u32; N_FW_FAST]; 4];
    let mut bb_h = [[0.0f32; 32]; 4];
    let mut bb_lg_hi = [[0.0f32; 16]; 4];
    let mut bb_lg_lo = [[0.0f32; 16]; 4];
    let mut r_hi = [[[0i8; 16]; N_FW_FAST]; 4];
    let mut r_lo = [[[0i8; 16]; N_FW_FAST]; 4];
    let mut slot_hi = [[0usize; N_FW_FAST]; 4];
    let mut slot_lo = [[0usize; N_FW_FAST]; 4];
    let mut m_q8 = [[0i16; 16]; 4];
    let mut probs_q12 = [[256u16; 16]; 4];
    let mut cum = [[0u16; 17]; 4];

    let mut sc_start = 0usize;
    while sc_start < l {
        let sc_len = (l - sc_start).min(SC_STEPS);
        if pos + 32 > pay.len() {
            return Err("truncated super-chunk header".to_string());
        }
        let mut nw = [0u32; 4];
        let mut x = [0u32; 4];
        for s in 0..4 {
            let o = pos + s * 4;
            nw[s] = u32::from_le_bytes([pay[o], pay[o + 1], pay[o + 2], pay[o + 3]]);
        }
        for s in 0..4 {
            let o = pos + 16 + s * 4;
            x[s] = u32::from_le_bytes([pay[o], pay[o + 1], pay[o + 2], pay[o + 3]]);
        }

        let mut r_off = [0usize; 4];
        let mut r_end = [0usize; 4];
        let mut off = pos + 32;
        for s in 0..4 {
            let bytes = (nw[s] as usize)
                .checked_mul(2)
                .ok_or_else(|| "super-chunk stream length overflow".to_string())?;
            let end = off
                .checked_add(bytes)
                .ok_or_else(|| "super-chunk stream offset overflow".to_string())?;
            if end > pay.len() {
                return Err("truncated super-chunk rANS stream".to_string());
            }
            r_off[s] = off;
            r_end[s] = end;
            off = end;
        }
        pos = off;

        for j in 0..sc_len {
            let t = sc_start + j;
            let run_bb = t < FAST_BB_WARMUP;
            let upd_gate = (t < 64) || ((t & 7) == 0);
            let use_cache = !run_bb && !upd_gate;

            let mut hi = [0usize; 4];
            let mut lo = [0usize; 4];
            let mut ctx3_computed = false;
            let mut bb_h_computed = false;

            /* ---- HIGH NIBBLE ---- */
            let gwh = [
                quant_gw(ctx.fw.w_hi[1]),
                quant_gw(ctx.fw.w_hi[2]),
                quant_gw(ctx.fw.w_hi[3]),
            ];
            let sum_gwh = (gwh[0] as i32) + (gwh[1] as i32) + (gwh[2] as i32);
            let w0_hi = if run_bb { relu_w(ctx.fw.w_hi[0]) } else { 0.0 };
            let active_hi = (sum_gwh > 0) || (w0_hi > 0.0);

            if !active_hi && !upd_gate {
                for s in 0..4 {
                    let xs = x[s];
                    let v = xs & (TFREQ - 1);
                    hi[s] = (v >> 8) as usize;
                    let nx = 256 * (xs >> PREC) + (v & 255);
                    x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                }
            } else {
                for s in 0..4 {
                    let c = compute_ctx3(h8[s]);
                    ctx3[s] = c;
                    slot_hi[s] = [
                        c[0] as usize,
                        (c[1] as usize) & FAST_HI1_MASK,
                        (c[2] as usize) & FAST_HI2_MASK,
                    ];
                }
                ctx3_computed = true;

                let mut hit = [false; 4];
                let mut freq = [256u32; 4];

                if !active_hi {
                    for s in 0..4 {
                        let [s0, s1, s2] = slot_hi[s];
                        unsafe {
                            r_hi[s] = [
                                *ctx.fw.hi0.get_unchecked(s0),
                                *ctx.fw.hi1.get_unchecked(s1),
                                *ctx.fw.hi2.get_unchecked(s2),
                            ];
                        }
                        if run_bb {
                            let h = h8[s];
                            bb.forward_hi(
                                (h & 0xFF) as usize,
                                ((h >> 8) & 0xFF) as usize,
                                ((h >> 16) & 0xFF) as usize,
                                ((h >> 24) & 0xFF) as usize,
                                &mut bb_h[s],
                                &mut bb_lg_hi[s],
                            );
                        }
                    }
                    if run_bb {
                        bb_h_computed = true;
                    }
                    probs_q12 = [[256u16; 16]; 4];
                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        hi[s] = (v >> 8) as usize;
                        let nx = 256 * (xs >> PREC) + (v & 255);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                    }
                } else {
                    if use_cache {
                        let ep = (ctx.hi_epoch as u64) << 32;
                        for s in 0..4 {
                            let [s0, s1, s2] = slot_hi[s];
                            let key = (s0 as u32) | ((s1 as u32) << 8) | ((s2 as u32) << 18);
                            let tag = ep | (key as u64);
                            let cidx = (s0 ^ s1 ^ s2) & CDF_CACHE_MASK;
                            let entry = unsafe { ctx.cdf_cache.get_unchecked_mut(cidx) };
                            if entry.tag == tag {
                                cum[s] = entry.cum;
                                hit[s] = true;
                            } else {
                                let (v0, v1, v2) = unsafe {
                                    (
                                        ctx.fw.hi0.get_unchecked(s0),
                                        ctx.fw.hi1.get_unchecked(s1),
                                        ctx.fw.hi2.get_unchecked(s2),
                                    )
                                };
                                K::mix_fw_3_i8_to_i16(
                                    v0,
                                    v1,
                                    v2,
                                    &gwh,
                                    &ctx.fw.bias_hi_q8,
                                    &mut m_q8[s],
                                );
                                K::softmax_quantize_i16(
                                    &m_q8[s],
                                    &mut probs_q12[s],
                                    &mut cum[s],
                                );
                                entry.tag = tag;
                                entry.cum = cum[s];
                            }
                        }
                    } else {
                        for s in 0..4 {
                            let [s0, s1, s2] = slot_hi[s];
                            let (v0, v1, v2) = unsafe {
                                (
                                    ctx.fw.hi0.get_unchecked(s0),
                                    ctx.fw.hi1.get_unchecked(s1),
                                    ctx.fw.hi2.get_unchecked(s2),
                                )
                            };
                            if upd_gate {
                                r_hi[s] = [*v0, *v1, *v2];
                            }
                            K::mix_fw_3_i8_to_i16(
                                v0,
                                v1,
                                v2,
                                &gwh,
                                &ctx.fw.bias_hi_q8,
                                &mut m_q8[s],
                            );
                            if run_bb {
                                let h = h8[s];
                                bb.forward_hi(
                                    (h & 0xFF) as usize,
                                    ((h >> 8) & 0xFF) as usize,
                                    ((h >> 16) & 0xFF) as usize,
                                    ((h >> 24) & 0xFF) as usize,
                                    &mut bb_h[s],
                                    &mut bb_lg_hi[s],
                                );
                                add_bb_logits_q8(&mut m_q8[s], &bb_lg_hi[s], w0_hi);
                            }
                            K::softmax_quantize_i16(&m_q8[s], &mut probs_q12[s], &mut cum[s]);
                        }
                        if run_bb {
                            bb_h_computed = true;
                        }
                    }

                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        let sym = K::rans_find_sym(&cum[s], v);
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        let nx = f * (xs >> PREC) + (v - c);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                        hi[s] = sym;
                        freq[s] = f;
                    }
                }

                for s in 0..4 {
                    if hit[s] && freq[s] <= FAST_SKIP_THRESH {
                        let [s0, s1, s2] = slot_hi[s];
                        let (v0, v1, v2) = unsafe {
                            (
                                ctx.fw.hi0.get_unchecked(s0),
                                ctx.fw.hi1.get_unchecked(s1),
                                ctx.fw.hi2.get_unchecked(s2),
                            )
                        };
                        let mut ms_q8 = [0i16; 16];
                        K::mix_fw_3_i8_to_i16(
                            v0,
                            v1,
                            v2,
                            &gwh,
                            &ctx.fw.bias_hi_q8,
                            &mut ms_q8,
                        );
                        let mut dummy_cum = [0u16; 17];
                        K::softmax_quantize_i16(&ms_q8, &mut probs_q12[s], &mut dummy_cum);
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                let mut updated_hi = false;
                for s in 0..4 {
                    if freq[s] <= FAST_SKIP_THRESH || upd_gate {
                        updated_hi = true;
                        let sym = hi[s];
                        if active_hi {
                            K::update_bias_row_int(
                                &mut ctx.fw.bias_hi_q8,
                                &probs_q12[s],
                                sym,
                                LR_BIAS_Q8,
                            );
                        }
                        if upd_gate {
                            if run_bb {
                                let d = dot_grad_f32_q12(&probs_q12[s], sym, &bb_lg_hi[s]);
                                ctx.fw.w_hi[0] = (ctx.fw.w_hi[0] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                            for k in 0..N_FW_FAST {
                                let d = K::dot_grad_i8_int(&probs_q12[s], sym, &r_hi[s][k]);
                                ctx.fw.w_hi[k + 1] = (ctx.fw.w_hi[k + 1] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                        }
                        if freq[s] <= FAST_SKIP_THRESH {
                            unsafe {
                                K::update_i8_row_int(
                                    ctx.fw.hi0.get_unchecked_mut(slot_hi[s][0]),
                                    &probs_q12[s],
                                    sym,
                                    lr0,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi1.get_unchecked_mut(slot_hi[s][1]),
                                    &probs_q12[s],
                                    sym,
                                    lr1,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi2.get_unchecked_mut(slot_hi[s][2]),
                                    &probs_q12[s],
                                    sym,
                                    lr2,
                                );
                            }
                        }
                    }
                }
                if updated_hi {
                    bump_epoch(&mut ctx.hi_epoch, &mut ctx.cdf_cache[0..CDF_CACHE_HALF]);
                }
            }

            /* ---- LOW NIBBLE ---- */
            let gwl = [
                quant_gw(ctx.fw.w_lo[1]),
                quant_gw(ctx.fw.w_lo[2]),
                quant_gw(ctx.fw.w_lo[3]),
            ];
            let sum_gwl = (gwl[0] as i32) + (gwl[1] as i32) + (gwl[2] as i32);
            let w0_lo = if run_bb { relu_w(ctx.fw.w_lo[0]) } else { 0.0 };
            let active_lo = (sum_gwl > 0) || (w0_lo > 0.0);

            if !active_lo && !upd_gate {
                for s in 0..4 {
                    let xs = x[s];
                    let v = xs & (TFREQ - 1);
                    lo[s] = (v >> 8) as usize;
                    let nx = 256 * (xs >> PREC) + (v & 255);
                    x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                }
            } else {
                if !ctx3_computed {
                    for s in 0..4 {
                        ctx3[s] = compute_ctx3(h8[s]);
                    }
                }
                if run_bb && !bb_h_computed {
                    let mut dummy = [0.0f32; 16];
                    for s in 0..4 {
                        let h = h8[s];
                        bb.forward_hi(
                            (h & 0xFF) as usize,
                            ((h >> 8) & 0xFF) as usize,
                            ((h >> 16) & 0xFF) as usize,
                            ((h >> 24) & 0xFF) as usize,
                            &mut bb_h[s],
                            &mut dummy,
                        );
                    }
                }

                for s in 0..4 {
                    let hi_mix = (hi[s] as u32).wrapping_mul(0x9e37_79b9);
                    let s0 = (((ctx3[s][0] as usize) << 4) | hi[s]) & FAST_LO0_MASK;
                    let s1 = ((ctx3[s][1] ^ hi_mix) as usize) & FAST_LO1_MASK;
                    let s2 = ((ctx3[s][2] ^ hi_mix) as usize) & FAST_LO2_MASK;
                    slot_lo[s] = [s0, s1, s2];
                }

                let mut hit = [false; 4];
                let mut freq = [256u32; 4];

                if !active_lo {
                    for s in 0..4 {
                        let [s0, s1, s2] = slot_lo[s];
                        unsafe {
                            r_lo[s] = [
                                *ctx.fw.lo0.get_unchecked(s0),
                                *ctx.fw.lo1.get_unchecked(s1),
                                *ctx.fw.lo2.get_unchecked(s2),
                            ];
                        }
                        if run_bb {
                            bb.forward_lo(&bb_h[s], hi[s], &mut bb_lg_lo[s]);
                        }
                    }
                    probs_q12 = [[256u16; 16]; 4];
                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        lo[s] = (v >> 8) as usize;
                        let nx = 256 * (xs >> PREC) + (v & 255);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                    }
                } else {
                    if use_cache {
                        let ep = (ctx.lo_epoch as u64) << 32;
                        for s in 0..4 {
                            let [s0, s1, s2] = slot_lo[s];
                            let key = (s0 as u32) | ((s1 as u32) << 11) | ((s2 as u32) << 21);
                            let tag = ep | (key as u64);
                            let cidx = CDF_CACHE_HALF | ((s0 ^ s1 ^ s2) & CDF_CACHE_MASK);
                            let entry = unsafe { ctx.cdf_cache.get_unchecked_mut(cidx) };
                            if entry.tag == tag {
                                cum[s] = entry.cum;
                                hit[s] = true;
                            } else {
                                let (v0, v1, v2) = unsafe {
                                    (
                                        ctx.fw.lo0.get_unchecked(s0),
                                        ctx.fw.lo1.get_unchecked(s1),
                                        ctx.fw.lo2.get_unchecked(s2),
                                    )
                                };
                                K::mix_fw_3_i8_to_i16(
                                    v0,
                                    v1,
                                    v2,
                                    &gwl,
                                    &ctx.fw.bias_lo_q8,
                                    &mut m_q8[s],
                                );
                                K::softmax_quantize_i16(
                                    &m_q8[s],
                                    &mut probs_q12[s],
                                    &mut cum[s],
                                );
                                entry.tag = tag;
                                entry.cum = cum[s];
                            }
                        }
                    } else {
                        for s in 0..4 {
                            let [s0, s1, s2] = slot_lo[s];
                            let (v0, v1, v2) = unsafe {
                                (
                                    ctx.fw.lo0.get_unchecked(s0),
                                    ctx.fw.lo1.get_unchecked(s1),
                                    ctx.fw.lo2.get_unchecked(s2),
                                )
                            };
                            if upd_gate {
                                r_lo[s] = [*v0, *v1, *v2];
                            }
                            K::mix_fw_3_i8_to_i16(
                                v0,
                                v1,
                                v2,
                                &gwl,
                                &ctx.fw.bias_lo_q8,
                                &mut m_q8[s],
                            );
                            if run_bb {
                                bb.forward_lo(&bb_h[s], hi[s], &mut bb_lg_lo[s]);
                                add_bb_logits_q8(&mut m_q8[s], &bb_lg_lo[s], w0_lo);
                            }
                            K::softmax_quantize_i16(&m_q8[s], &mut probs_q12[s], &mut cum[s]);
                        }
                    }

                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        let sym = K::rans_find_sym(&cum[s], v);
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        let nx = f * (xs >> PREC) + (v - c);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                        lo[s] = sym;
                        freq[s] = f;
                    }
                }

                for s in 0..4 {
                    if hit[s] && freq[s] <= FAST_SKIP_THRESH {
                        let [s0, s1, s2] = slot_lo[s];
                        let (v0, v1, v2) = unsafe {
                            (
                                ctx.fw.lo0.get_unchecked(s0),
                                ctx.fw.lo1.get_unchecked(s1),
                                ctx.fw.lo2.get_unchecked(s2),
                            )
                        };
                        let mut ms_q8 = [0i16; 16];
                        K::mix_fw_3_i8_to_i16(
                            v0,
                            v1,
                            v2,
                            &gwl,
                            &ctx.fw.bias_lo_q8,
                            &mut ms_q8,
                        );
                        let mut dummy_cum = [0u16; 17];
                        K::softmax_quantize_i16(&ms_q8, &mut probs_q12[s], &mut dummy_cum);
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                let mut updated_lo = false;
                for s in 0..4 {
                    if freq[s] <= FAST_SKIP_THRESH || upd_gate {
                        updated_lo = true;
                        let sym = lo[s];
                        if active_lo {
                            K::update_bias_row_int(
                                &mut ctx.fw.bias_lo_q8,
                                &probs_q12[s],
                                sym,
                                LR_BIAS_Q8,
                            );
                        }
                        if upd_gate {
                            if run_bb {
                                let d = dot_grad_f32_q12(&probs_q12[s], sym, &bb_lg_lo[s]);
                                ctx.fw.w_lo[0] = (ctx.fw.w_lo[0] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                            for k in 0..N_FW_FAST {
                                let d = K::dot_grad_i8_int(&probs_q12[s], sym, &r_lo[s][k]);
                                ctx.fw.w_lo[k + 1] = (ctx.fw.w_lo[k + 1] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                        }
                        if freq[s] <= FAST_SKIP_THRESH {
                            unsafe {
                                K::update_i8_row_int(
                                    ctx.fw.lo0.get_unchecked_mut(slot_lo[s][0]),
                                    &probs_q12[s],
                                    sym,
                                    lr0,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo1.get_unchecked_mut(slot_lo[s][1]),
                                    &probs_q12[s],
                                    sym,
                                    lr1,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo2.get_unchecked_mut(slot_lo[s][2]),
                                    &probs_q12[s],
                                    sym,
                                    lr2,
                                );
                            }
                        }
                    }
                }
                if updated_lo {
                    bump_epoch(
                        &mut ctx.lo_epoch,
                        &mut ctx.cdf_cache[CDF_CACHE_HALF..CDF_CACHE_SIZE],
                    );
                }
            }

            for s in 0..4 {
                let bv = ((hi[s] << 4) | lo[s]) as u8;
                unsafe { *out.get_unchecked_mut(s * l + t) = bv };
                h8[s] = (h8[s] << 8) | (bv as u64);
            }
        }

        sc_start += SC_STEPS;
    }

    Ok(())
}

/* ============================== 5-Layer Block Codec (Balanced / Max-Ratio) ============================== */

fn compress_block_5layer(
    bb: &Model,
    ctx: &mut WorkerContext,
    data: &[u8],
    out: &mut Vec<u8>,
    skip_thresh: u32,
    bb_warmup: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above.
        unsafe { compress_block_5layer_avx2(bb, ctx, data, out, skip_thresh, bb_warmup) };
        return;
    }
    compress_block_5layer_impl::<simd::DefaultKernel>(bb, ctx, data, out, skip_thresh, bb_warmup);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn compress_block_5layer_avx2(
    bb: &Model,
    ctx: &mut WorkerContext,
    data: &[u8],
    out: &mut Vec<u8>,
    skip_thresh: u32,
    bb_warmup: usize,
) {
    compress_block_5layer_impl::<simd::x86::Avx2Kernel>(bb, ctx, data, out, skip_thresh, bb_warmup);
}

#[inline(always)]
fn compress_block_5layer_impl<K: simd::SimdKernel>(
    bb: &Model,
    ctx: &mut WorkerContext,
    data: &[u8],
    out: &mut Vec<u8>,
    skip_thresh: u32,
    bb_warmup: usize,
) {
    ctx.fw.reset_full();
    bump_epoch(&mut ctx.hi_epoch, &mut ctx.cdf_cache[0..CDF_CACHE_HALF]);
    bump_epoch(
        &mut ctx.lo_epoch,
        &mut ctx.cdf_cache[CDF_CACHE_HALF..CDF_CACHE_SIZE],
    );

    out.clear();
    out.reserve(data.len() / 2 + 4096);

    let n = data.len();
    let l = n / 4;
    let rem = n - l * 4;
    out.push(rem as u8);
    out.extend_from_slice(&data[l * 4..n]);
    if l == 0 {
        return;
    }

    let src: [&[u8]; 4] = [
        &data[0..l],
        &data[l..2 * l],
        &data[2 * l..3 * l],
        &data[3 * l..4 * l],
    ];
    let mut h8 = [0u64; 4];
    let mut h_hi = [0u64; 4];

    let [lr0, lr1, lr2, lr3, lr4] = LR_FW_INT;

    let mut ctx5 = [[0u32; N_FW]; 4];
    let mut bb_h = [[0.0f32; 32]; 4];
    let mut bb_lg_hi = [[0.0f32; 16]; 4];
    let mut bb_lg_lo = [[0.0f32; 16]; 4];
    let mut r_hi = [[[0i8; 16]; N_FW]; 4];
    let mut r_lo = [[[0i8; 16]; N_FW]; 4];
    let mut slot_hi = [[0usize; N_FW]; 4];
    let mut slot_lo = [[0usize; N_FW]; 4];
    let mut m_q8 = [[0i16; 16]; 4];
    let mut probs_q12 = [[256u16; 16]; 4];
    let mut cum = [[0u16; 17]; 4];

    let mut sc_start = 0usize;
    while sc_start < l {
        let sc_len = (l - sc_start).min(SC_STEPS);

        for j in 0..sc_len {
            let t = sc_start + j;
            let run_bb = t < bb_warmup;
            let upd_gate = (t < 64) || ((t & 7) == 0);
            let use_cache = !run_bb && !upd_gate;

            let mut b = [0u8; 4];
            let mut hi = [0usize; 4];
            let mut lo = [0usize; 4];
            for s in 0..4 {
                let bv = unsafe { *src[s].get_unchecked(t) };
                b[s] = bv;
                hi[s] = (bv >> 4) as usize;
                lo[s] = (bv & 15) as usize;
            }

            let mut ctx5_computed = false;
            let mut bb_h_computed = false;

            /* ---- HIGH NIBBLE ---- */
            let mut gwh = [0i8; N_FW];
            let mut sum_gwh = 0i32;
            for k in 0..N_FW {
                gwh[k] = quant_gw(ctx.fw.w_hi[k + 1]);
                sum_gwh += gwh[k] as i32;
            }
            let w0_hi = if run_bb { relu_w(ctx.fw.w_hi[0]) } else { 0.0 };
            let active_hi = (sum_gwh > 0) || (w0_hi > 0.0);

            if !active_hi && !upd_gate {
                for s in 0..4 {
                    unsafe {
                        *ctx.sym_buf[s].get_unchecked_mut(j * 2) =
                            (((hi[s] as u32) * 256) << 16) | 256;
                    }
                }
            } else {
                for s in 0..4 {
                    ctx5[s] = compute_ctx5(h8[s], h_hi[s]);
                    slot_hi[s] = [
                        ctx5[s][0] as usize,
                        (ctx5[s][1] as usize) & HI1_MASK,
                        (ctx5[s][2] as usize) & HI2_MASK,
                        (ctx5[s][3] as usize) & HI3_MASK,
                        (ctx5[s][4] as usize) & HI4_MASK,
                    ];
                }
                ctx5_computed = true;

                let mut hit = [false; 4];
                let mut freq = [256u32; 4];

                if !active_hi {
                    for s in 0..4 {
                        let [s0, s1, s2, s3, s4] = slot_hi[s];
                        unsafe {
                            r_hi[s] = [
                                *ctx.fw.hi0.get_unchecked(s0),
                                *ctx.fw.hi1.get_unchecked(s1),
                                *ctx.fw.hi2.get_unchecked(s2),
                                *ctx.fw.hi3.get_unchecked(s3),
                                *ctx.fw.hi4.get_unchecked(s4),
                            ];
                        }
                        if run_bb {
                            let h = h8[s];
                            bb.forward_hi(
                                (h & 0xFF) as usize,
                                ((h >> 8) & 0xFF) as usize,
                                ((h >> 16) & 0xFF) as usize,
                                ((h >> 24) & 0xFF) as usize,
                                &mut bb_h[s],
                                &mut bb_lg_hi[s],
                            );
                        }
                    }
                    if run_bb {
                        bb_h_computed = true;
                    }
                    probs_q12 = [[256u16; 16]; 4];
                    for s in 0..4 {
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2) =
                                (((hi[s] as u32) * 256) << 16) | 256;
                        }
                    }
                } else {
                    if use_cache {
                        let ep = (ctx.hi_epoch as u64) << 32;
                        for s in 0..4 {
                            let [s0, s1, s2, s3, s4] = slot_hi[s];
                            let key = hash32(
                                (s0 as u32) ^ ((s1 as u32) << 8) ^ ((s2 as u32) << 19),
                            ) ^ hash32((s3 as u32) ^ ((s4 as u32) << 12));
                            let tag = ep | (key as u64);
                            let cidx = (key as usize) & CDF_CACHE_MASK;
                            let entry = unsafe { ctx.cdf_cache.get_unchecked_mut(cidx) };
                            if entry.tag == tag {
                                cum[s] = entry.cum;
                                hit[s] = true;
                            } else {
                                let (v0, v1, v2, v3, v4) = unsafe {
                                    (
                                        ctx.fw.hi0.get_unchecked(s0),
                                        ctx.fw.hi1.get_unchecked(s1),
                                        ctx.fw.hi2.get_unchecked(s2),
                                        ctx.fw.hi3.get_unchecked(s3),
                                        ctx.fw.hi4.get_unchecked(s4),
                                    )
                                };
                                K::mix_fw_5_i8_to_i16(
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                    v4,
                                    &gwh,
                                    &ctx.fw.bias_hi_q8,
                                    &mut m_q8[s],
                                );
                                K::softmax_quantize_i16(
                                    &m_q8[s],
                                    &mut probs_q12[s],
                                    &mut cum[s],
                                );
                                entry.tag = tag;
                                entry.cum = cum[s];
                            }
                        }
                    } else {
                        for s in 0..4 {
                            let [s0, s1, s2, s3, s4] = slot_hi[s];
                            let (v0, v1, v2, v3, v4) = unsafe {
                                (
                                    ctx.fw.hi0.get_unchecked(s0),
                                    ctx.fw.hi1.get_unchecked(s1),
                                    ctx.fw.hi2.get_unchecked(s2),
                                    ctx.fw.hi3.get_unchecked(s3),
                                    ctx.fw.hi4.get_unchecked(s4),
                                )
                            };
                            if upd_gate {
                                r_hi[s] = [*v0, *v1, *v2, *v3, *v4];
                            }
                            K::mix_fw_5_i8_to_i16(
                                v0,
                                v1,
                                v2,
                                v3,
                                v4,
                                &gwh,
                                &ctx.fw.bias_hi_q8,
                                &mut m_q8[s],
                            );
                            if run_bb {
                                let h = h8[s];
                                bb.forward_hi(
                                    (h & 0xFF) as usize,
                                    ((h >> 8) & 0xFF) as usize,
                                    ((h >> 16) & 0xFF) as usize,
                                    ((h >> 24) & 0xFF) as usize,
                                    &mut bb_h[s],
                                    &mut bb_lg_hi[s],
                                );
                                add_bb_logits_q8(&mut m_q8[s], &bb_lg_hi[s], w0_hi);
                            }
                            K::softmax_quantize_i16(&m_q8[s], &mut probs_q12[s], &mut cum[s]);
                        }
                        if run_bb {
                            bb_h_computed = true;
                        }
                    }

                    for s in 0..4 {
                        let sym = hi[s];
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        freq[s] = f;
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2) = (c << 16) | f;
                        }
                    }
                }

                for s in 0..4 {
                    if hit[s] && freq[s] <= skip_thresh {
                        let [s0, s1, s2, s3, s4] = slot_hi[s];
                        let (v0, v1, v2, v3, v4) = unsafe {
                            (
                                ctx.fw.hi0.get_unchecked(s0),
                                ctx.fw.hi1.get_unchecked(s1),
                                ctx.fw.hi2.get_unchecked(s2),
                                ctx.fw.hi3.get_unchecked(s3),
                                ctx.fw.hi4.get_unchecked(s4),
                            )
                        };
                        let mut ms_q8 = [0i16; 16];
                        K::mix_fw_5_i8_to_i16(
                            v0,
                            v1,
                            v2,
                            v3,
                            v4,
                            &gwh,
                            &ctx.fw.bias_hi_q8,
                            &mut ms_q8,
                        );
                        let mut dummy_cum = [0u16; 17];
                        K::softmax_quantize_i16(&ms_q8, &mut probs_q12[s], &mut dummy_cum);
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                let mut updated_hi = false;
                for s in 0..4 {
                    if freq[s] <= skip_thresh || upd_gate {
                        updated_hi = true;
                        let sym = hi[s];
                        if active_hi {
                            K::update_bias_row_int(
                                &mut ctx.fw.bias_hi_q8,
                                &probs_q12[s],
                                sym,
                                LR_BIAS_Q8,
                            );
                        }
                        if upd_gate {
                            if run_bb {
                                let d = dot_grad_f32_q12(&probs_q12[s], sym, &bb_lg_hi[s]);
                                ctx.fw.w_hi[0] = (ctx.fw.w_hi[0] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                            for k in 0..N_FW {
                                let d = K::dot_grad_i8_int(&probs_q12[s], sym, &r_hi[s][k]);
                                ctx.fw.w_hi[k + 1] = (ctx.fw.w_hi[k + 1] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                        }
                        if freq[s] <= skip_thresh {
                            unsafe {
                                K::update_i8_row_int(
                                    ctx.fw.hi0.get_unchecked_mut(slot_hi[s][0]),
                                    &probs_q12[s],
                                    sym,
                                    lr0,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi1.get_unchecked_mut(slot_hi[s][1]),
                                    &probs_q12[s],
                                    sym,
                                    lr1,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi2.get_unchecked_mut(slot_hi[s][2]),
                                    &probs_q12[s],
                                    sym,
                                    lr2,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi3.get_unchecked_mut(slot_hi[s][3]),
                                    &probs_q12[s],
                                    sym,
                                    lr3,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi4.get_unchecked_mut(slot_hi[s][4]),
                                    &probs_q12[s],
                                    sym,
                                    lr4,
                                );
                            }
                        }
                    }
                }
                if updated_hi {
                    bump_epoch(&mut ctx.hi_epoch, &mut ctx.cdf_cache[0..CDF_CACHE_HALF]);
                }
            }

            /* ---- LOW NIBBLE ---- */
            let mut gwl = [0i8; N_FW];
            let mut sum_gwl = 0i32;
            for k in 0..N_FW {
                gwl[k] = quant_gw(ctx.fw.w_lo[k + 1]);
                sum_gwl += gwl[k] as i32;
            }
            let w0_lo = if run_bb { relu_w(ctx.fw.w_lo[0]) } else { 0.0 };
            let active_lo = (sum_gwl > 0) || (w0_lo > 0.0);

            if !active_lo && !upd_gate {
                for s in 0..4 {
                    unsafe {
                        *ctx.sym_buf[s].get_unchecked_mut(j * 2 + 1) =
                            (((lo[s] as u32) * 256) << 16) | 256;
                    }
                }
            } else {
                if !ctx5_computed {
                    for s in 0..4 {
                        ctx5[s] = compute_ctx5(h8[s], h_hi[s]);
                    }
                }
                if run_bb && !bb_h_computed {
                    let mut dummy = [0.0f32; 16];
                    for s in 0..4 {
                        let h = h8[s];
                        bb.forward_hi(
                            (h & 0xFF) as usize,
                            ((h >> 8) & 0xFF) as usize,
                            ((h >> 16) & 0xFF) as usize,
                            ((h >> 24) & 0xFF) as usize,
                            &mut bb_h[s],
                            &mut dummy,
                        );
                    }
                }

                for s in 0..4 {
                    let hi_mix = (hi[s] as u32).wrapping_mul(0x9e37_79b9);
                    slot_lo[s] = [
                        ((ctx5[s][0] as usize) << 4) | hi[s],
                        ((ctx5[s][1] ^ hi_mix) as usize) & LO1_MASK,
                        ((ctx5[s][2] ^ hi_mix) as usize) & LO2_MASK,
                        ((ctx5[s][3] ^ hi_mix) as usize) & LO3_MASK,
                        ((ctx5[s][4] ^ hi_mix) as usize) & LO4_MASK,
                    ];
                }

                let mut hit = [false; 4];
                let mut freq = [256u32; 4];

                if !active_lo {
                    for s in 0..4 {
                        let [s0, s1, s2, s3, s4] = slot_lo[s];
                        unsafe {
                            r_lo[s] = [
                                *ctx.fw.lo0.get_unchecked(s0),
                                *ctx.fw.lo1.get_unchecked(s1),
                                *ctx.fw.lo2.get_unchecked(s2),
                                *ctx.fw.lo3.get_unchecked(s3),
                                *ctx.fw.lo4.get_unchecked(s4),
                            ];
                        }
                        if run_bb {
                            bb.forward_lo(&bb_h[s], hi[s], &mut bb_lg_lo[s]);
                        }
                    }
                    probs_q12 = [[256u16; 16]; 4];
                    for s in 0..4 {
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2 + 1) =
                                (((lo[s] as u32) * 256) << 16) | 256;
                        }
                    }
                } else {
                    if use_cache {
                        let ep = (ctx.lo_epoch as u64) << 32;
                        for s in 0..4 {
                            let [s0, s1, s2, s3, s4] = slot_lo[s];
                            let key = hash32(
                                (s0 as u32) ^ ((s1 as u32) << 12) ^ ((s2 as u32) << 20),
                            ) ^ hash32((s3 as u32) ^ ((s4 as u32) << 12));
                            let tag = ep | (key as u64);
                            let cidx = CDF_CACHE_HALF | ((key as usize) & CDF_CACHE_MASK);
                            let entry = unsafe { ctx.cdf_cache.get_unchecked_mut(cidx) };
                            if entry.tag == tag {
                                cum[s] = entry.cum;
                                hit[s] = true;
                            } else {
                                let (v0, v1, v2, v3, v4) = unsafe {
                                    (
                                        ctx.fw.lo0.get_unchecked(s0),
                                        ctx.fw.lo1.get_unchecked(s1),
                                        ctx.fw.lo2.get_unchecked(s2),
                                        ctx.fw.lo3.get_unchecked(s3),
                                        ctx.fw.lo4.get_unchecked(s4),
                                    )
                                };
                                K::mix_fw_5_i8_to_i16(
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                    v4,
                                    &gwl,
                                    &ctx.fw.bias_lo_q8,
                                    &mut m_q8[s],
                                );
                                K::softmax_quantize_i16(
                                    &m_q8[s],
                                    &mut probs_q12[s],
                                    &mut cum[s],
                                );
                                entry.tag = tag;
                                entry.cum = cum[s];
                            }
                        }
                    } else {
                        for s in 0..4 {
                            let [s0, s1, s2, s3, s4] = slot_lo[s];
                            let (v0, v1, v2, v3, v4) = unsafe {
                                (
                                    ctx.fw.lo0.get_unchecked(s0),
                                    ctx.fw.lo1.get_unchecked(s1),
                                    ctx.fw.lo2.get_unchecked(s2),
                                    ctx.fw.lo3.get_unchecked(s3),
                                    ctx.fw.lo4.get_unchecked(s4),
                                )
                            };
                            if upd_gate {
                                r_lo[s] = [*v0, *v1, *v2, *v3, *v4];
                            }
                            K::mix_fw_5_i8_to_i16(
                                v0,
                                v1,
                                v2,
                                v3,
                                v4,
                                &gwl,
                                &ctx.fw.bias_lo_q8,
                                &mut m_q8[s],
                            );
                            if run_bb {
                                bb.forward_lo(&bb_h[s], hi[s], &mut bb_lg_lo[s]);
                                add_bb_logits_q8(&mut m_q8[s], &bb_lg_lo[s], w0_lo);
                            }
                            K::softmax_quantize_i16(&m_q8[s], &mut probs_q12[s], &mut cum[s]);
                        }
                    }

                    for s in 0..4 {
                        let sym = lo[s];
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        freq[s] = f;
                        unsafe {
                            *ctx.sym_buf[s].get_unchecked_mut(j * 2 + 1) = (c << 16) | f;
                        }
                    }
                }

                for s in 0..4 {
                    if hit[s] && freq[s] <= skip_thresh {
                        let [s0, s1, s2, s3, s4] = slot_lo[s];
                        let (v0, v1, v2, v3, v4) = unsafe {
                            (
                                ctx.fw.lo0.get_unchecked(s0),
                                ctx.fw.lo1.get_unchecked(s1),
                                ctx.fw.lo2.get_unchecked(s2),
                                ctx.fw.lo3.get_unchecked(s3),
                                ctx.fw.lo4.get_unchecked(s4),
                            )
                        };
                        let mut ms_q8 = [0i16; 16];
                        K::mix_fw_5_i8_to_i16(
                            v0,
                            v1,
                            v2,
                            v3,
                            v4,
                            &gwl,
                            &ctx.fw.bias_lo_q8,
                            &mut ms_q8,
                        );
                        let mut dummy_cum = [0u16; 17];
                        K::softmax_quantize_i16(&ms_q8, &mut probs_q12[s], &mut dummy_cum);
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                let mut updated_lo = false;
                for s in 0..4 {
                    if freq[s] <= skip_thresh || upd_gate {
                        updated_lo = true;
                        let sym = lo[s];
                        if active_lo {
                            K::update_bias_row_int(
                                &mut ctx.fw.bias_lo_q8,
                                &probs_q12[s],
                                sym,
                                LR_BIAS_Q8,
                            );
                        }
                        if upd_gate {
                            if run_bb {
                                let d = dot_grad_f32_q12(&probs_q12[s], sym, &bb_lg_lo[s]);
                                ctx.fw.w_lo[0] = (ctx.fw.w_lo[0] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                            for k in 0..N_FW {
                                let d = K::dot_grad_i8_int(&probs_q12[s], sym, &r_lo[s][k]);
                                ctx.fw.w_lo[k + 1] = (ctx.fw.w_lo[k + 1] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                        }
                        if freq[s] <= skip_thresh {
                            unsafe {
                                K::update_i8_row_int(
                                    ctx.fw.lo0.get_unchecked_mut(slot_lo[s][0]),
                                    &probs_q12[s],
                                    sym,
                                    lr0,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo1.get_unchecked_mut(slot_lo[s][1]),
                                    &probs_q12[s],
                                    sym,
                                    lr1,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo2.get_unchecked_mut(slot_lo[s][2]),
                                    &probs_q12[s],
                                    sym,
                                    lr2,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo3.get_unchecked_mut(slot_lo[s][3]),
                                    &probs_q12[s],
                                    sym,
                                    lr3,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo4.get_unchecked_mut(slot_lo[s][4]),
                                    &probs_q12[s],
                                    sym,
                                    lr4,
                                );
                            }
                        }
                    }
                }
                if updated_lo {
                    bump_epoch(
                        &mut ctx.lo_epoch,
                        &mut ctx.cdf_cache[CDF_CACHE_HALF..CDF_CACHE_SIZE],
                    );
                }
            }

            for s in 0..4 {
                h_hi[s] = (h_hi[s] << 8) | (h8[s] >> 56);
                h8[s] = (h8[s] << 8) | (b[s] as u64);
            }
        }

        flush_rans_superchunk(ctx, sc_len, out);
        sc_start += SC_STEPS;
    }

    out.extend_from_slice(&[0u8; 8]);
}

fn decompress_block_5layer(
    bb: &Model,
    ctx: &mut WorkerContext,
    pay: &[u8],
    out_len: usize,
    out: &mut [u8],
    skip_thresh: u32,
    bb_warmup: usize,
) -> Result<(), String> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 availability verified above.
        return unsafe {
            decompress_block_5layer_avx2(bb, ctx, pay, out_len, out, skip_thresh, bb_warmup)
        };
    }
    decompress_block_5layer_impl::<simd::DefaultKernel>(
        bb,
        ctx,
        pay,
        out_len,
        out,
        skip_thresh,
        bb_warmup,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decompress_block_5layer_avx2(
    bb: &Model,
    ctx: &mut WorkerContext,
    pay: &[u8],
    out_len: usize,
    out: &mut [u8],
    skip_thresh: u32,
    bb_warmup: usize,
) -> Result<(), String> {
    decompress_block_5layer_impl::<simd::x86::Avx2Kernel>(
        bb,
        ctx,
        pay,
        out_len,
        out,
        skip_thresh,
        bb_warmup,
    )
}

#[inline(always)]
fn decompress_block_5layer_impl<K: simd::SimdKernel>(
    bb: &Model,
    ctx: &mut WorkerContext,
    pay: &[u8],
    out_len: usize,
    out: &mut [u8],
    skip_thresh: u32,
    bb_warmup: usize,
) -> Result<(), String> {
    if out.len() < out_len {
        return Err("output buffer too small for block".to_string());
    }
    ctx.fw.reset_full();
    bump_epoch(&mut ctx.hi_epoch, &mut ctx.cdf_cache[0..CDF_CACHE_HALF]);
    bump_epoch(
        &mut ctx.lo_epoch,
        &mut ctx.cdf_cache[CDF_CACHE_HALF..CDF_CACHE_SIZE],
    );

    let l = out_len / 4;
    if pay.is_empty() {
        return Err("truncated block payload".to_string());
    }
    let rem = pay[0] as usize;
    if rem != out_len - l * 4 || 1 + rem > pay.len() {
        return Err("corrupt block remainder header".to_string());
    }
    out[l * 4..l * 4 + rem].copy_from_slice(&pay[1..1 + rem]);
    if l == 0 {
        return Ok(());
    }

    let mut pos = 1 + rem;
    let mut h8 = [0u64; 4];
    let mut h_hi = [0u64; 4];

    let [lr0, lr1, lr2, lr3, lr4] = LR_FW_INT;

    let mut ctx5 = [[0u32; N_FW]; 4];
    let mut bb_h = [[0.0f32; 32]; 4];
    let mut bb_lg_hi = [[0.0f32; 16]; 4];
    let mut bb_lg_lo = [[0.0f32; 16]; 4];
    let mut r_hi = [[[0i8; 16]; N_FW]; 4];
    let mut r_lo = [[[0i8; 16]; N_FW]; 4];
    let mut slot_hi = [[0usize; N_FW]; 4];
    let mut slot_lo = [[0usize; N_FW]; 4];
    let mut m_q8 = [[0i16; 16]; 4];
    let mut probs_q12 = [[256u16; 16]; 4];
    let mut cum = [[0u16; 17]; 4];

    let mut sc_start = 0usize;
    while sc_start < l {
        let sc_len = (l - sc_start).min(SC_STEPS);
        if pos + 32 > pay.len() {
            return Err("truncated super-chunk header".to_string());
        }
        let mut nw = [0u32; 4];
        let mut x = [0u32; 4];
        for s in 0..4 {
            let o = pos + s * 4;
            nw[s] = u32::from_le_bytes([pay[o], pay[o + 1], pay[o + 2], pay[o + 3]]);
        }
        for s in 0..4 {
            let o = pos + 16 + s * 4;
            x[s] = u32::from_le_bytes([pay[o], pay[o + 1], pay[o + 2], pay[o + 3]]);
        }

        let mut r_off = [0usize; 4];
        let mut r_end = [0usize; 4];
        let mut off = pos + 32;
        for s in 0..4 {
            let bytes = (nw[s] as usize)
                .checked_mul(2)
                .ok_or_else(|| "super-chunk stream length overflow".to_string())?;
            let end = off
                .checked_add(bytes)
                .ok_or_else(|| "super-chunk stream offset overflow".to_string())?;
            if end > pay.len() {
                return Err("truncated super-chunk rANS stream".to_string());
            }
            r_off[s] = off;
            r_end[s] = end;
            off = end;
        }
        pos = off;

        for j in 0..sc_len {
            let t = sc_start + j;
            let run_bb = t < bb_warmup;
            let upd_gate = (t < 64) || ((t & 7) == 0);
            let use_cache = !run_bb && !upd_gate;

            let mut hi = [0usize; 4];
            let mut lo = [0usize; 4];
            let mut ctx5_computed = false;
            let mut bb_h_computed = false;

            /* ---- HIGH NIBBLE ---- */
            let mut gwh = [0i8; N_FW];
            let mut sum_gwh = 0i32;
            for k in 0..N_FW {
                gwh[k] = quant_gw(ctx.fw.w_hi[k + 1]);
                sum_gwh += gwh[k] as i32;
            }
            let w0_hi = if run_bb { relu_w(ctx.fw.w_hi[0]) } else { 0.0 };
            let active_hi = (sum_gwh > 0) || (w0_hi > 0.0);

            if !active_hi && !upd_gate {
                for s in 0..4 {
                    let xs = x[s];
                    let v = xs & (TFREQ - 1);
                    hi[s] = (v >> 8) as usize;
                    let nx = 256 * (xs >> PREC) + (v & 255);
                    x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                }
            } else {
                for s in 0..4 {
                    ctx5[s] = compute_ctx5(h8[s], h_hi[s]);
                    slot_hi[s] = [
                        ctx5[s][0] as usize,
                        (ctx5[s][1] as usize) & HI1_MASK,
                        (ctx5[s][2] as usize) & HI2_MASK,
                        (ctx5[s][3] as usize) & HI3_MASK,
                        (ctx5[s][4] as usize) & HI4_MASK,
                    ];
                }
                ctx5_computed = true;

                let mut hit = [false; 4];
                let mut freq = [256u32; 4];

                if !active_hi {
                    for s in 0..4 {
                        let [s0, s1, s2, s3, s4] = slot_hi[s];
                        unsafe {
                            r_hi[s] = [
                                *ctx.fw.hi0.get_unchecked(s0),
                                *ctx.fw.hi1.get_unchecked(s1),
                                *ctx.fw.hi2.get_unchecked(s2),
                                *ctx.fw.hi3.get_unchecked(s3),
                                *ctx.fw.hi4.get_unchecked(s4),
                            ];
                        }
                        if run_bb {
                            let h = h8[s];
                            bb.forward_hi(
                                (h & 0xFF) as usize,
                                ((h >> 8) & 0xFF) as usize,
                                ((h >> 16) & 0xFF) as usize,
                                ((h >> 24) & 0xFF) as usize,
                                &mut bb_h[s],
                                &mut bb_lg_hi[s],
                            );
                        }
                    }
                    if run_bb {
                        bb_h_computed = true;
                    }
                    probs_q12 = [[256u16; 16]; 4];
                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        hi[s] = (v >> 8) as usize;
                        let nx = 256 * (xs >> PREC) + (v & 255);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                    }
                } else {
                    if use_cache {
                        let ep = (ctx.hi_epoch as u64) << 32;
                        for s in 0..4 {
                            let [s0, s1, s2, s3, s4] = slot_hi[s];
                            let key = hash32(
                                (s0 as u32) ^ ((s1 as u32) << 8) ^ ((s2 as u32) << 19),
                            ) ^ hash32((s3 as u32) ^ ((s4 as u32) << 12));
                            let tag = ep | (key as u64);
                            let cidx = (key as usize) & CDF_CACHE_MASK;
                            let entry = unsafe { ctx.cdf_cache.get_unchecked_mut(cidx) };
                            if entry.tag == tag {
                                cum[s] = entry.cum;
                                hit[s] = true;
                            } else {
                                let (v0, v1, v2, v3, v4) = unsafe {
                                    (
                                        ctx.fw.hi0.get_unchecked(s0),
                                        ctx.fw.hi1.get_unchecked(s1),
                                        ctx.fw.hi2.get_unchecked(s2),
                                        ctx.fw.hi3.get_unchecked(s3),
                                        ctx.fw.hi4.get_unchecked(s4),
                                    )
                                };
                                K::mix_fw_5_i8_to_i16(
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                    v4,
                                    &gwh,
                                    &ctx.fw.bias_hi_q8,
                                    &mut m_q8[s],
                                );
                                K::softmax_quantize_i16(
                                    &m_q8[s],
                                    &mut probs_q12[s],
                                    &mut cum[s],
                                );
                                entry.tag = tag;
                                entry.cum = cum[s];
                            }
                        }
                    } else {
                        for s in 0..4 {
                            let [s0, s1, s2, s3, s4] = slot_hi[s];
                            let (v0, v1, v2, v3, v4) = unsafe {
                                (
                                    ctx.fw.hi0.get_unchecked(s0),
                                    ctx.fw.hi1.get_unchecked(s1),
                                    ctx.fw.hi2.get_unchecked(s2),
                                    ctx.fw.hi3.get_unchecked(s3),
                                    ctx.fw.hi4.get_unchecked(s4),
                                )
                            };
                            if upd_gate {
                                r_hi[s] = [*v0, *v1, *v2, *v3, *v4];
                            }
                            K::mix_fw_5_i8_to_i16(
                                v0,
                                v1,
                                v2,
                                v3,
                                v4,
                                &gwh,
                                &ctx.fw.bias_hi_q8,
                                &mut m_q8[s],
                            );
                            if run_bb {
                                let h = h8[s];
                                bb.forward_hi(
                                    (h & 0xFF) as usize,
                                    ((h >> 8) & 0xFF) as usize,
                                    ((h >> 16) & 0xFF) as usize,
                                    ((h >> 24) & 0xFF) as usize,
                                    &mut bb_h[s],
                                    &mut bb_lg_hi[s],
                                );
                                add_bb_logits_q8(&mut m_q8[s], &bb_lg_hi[s], w0_hi);
                            }
                            K::softmax_quantize_i16(&m_q8[s], &mut probs_q12[s], &mut cum[s]);
                        }
                        if run_bb {
                            bb_h_computed = true;
                        }
                    }

                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        let sym = K::rans_find_sym(&cum[s], v);
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        let nx = f * (xs >> PREC) + (v - c);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                        hi[s] = sym;
                        freq[s] = f;
                    }
                }

                for s in 0..4 {
                    if hit[s] && freq[s] <= skip_thresh {
                        let [s0, s1, s2, s3, s4] = slot_hi[s];
                        let (v0, v1, v2, v3, v4) = unsafe {
                            (
                                ctx.fw.hi0.get_unchecked(s0),
                                ctx.fw.hi1.get_unchecked(s1),
                                ctx.fw.hi2.get_unchecked(s2),
                                ctx.fw.hi3.get_unchecked(s3),
                                ctx.fw.hi4.get_unchecked(s4),
                            )
                        };
                        let mut ms_q8 = [0i16; 16];
                        K::mix_fw_5_i8_to_i16(
                            v0,
                            v1,
                            v2,
                            v3,
                            v4,
                            &gwh,
                            &ctx.fw.bias_hi_q8,
                            &mut ms_q8,
                        );
                        let mut dummy_cum = [0u16; 17];
                        K::softmax_quantize_i16(&ms_q8, &mut probs_q12[s], &mut dummy_cum);
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                let mut updated_hi = false;
                for s in 0..4 {
                    if freq[s] <= skip_thresh || upd_gate {
                        updated_hi = true;
                        let sym = hi[s];
                        if active_hi {
                            K::update_bias_row_int(
                                &mut ctx.fw.bias_hi_q8,
                                &probs_q12[s],
                                sym,
                                LR_BIAS_Q8,
                            );
                        }
                        if upd_gate {
                            if run_bb {
                                let d = dot_grad_f32_q12(&probs_q12[s], sym, &bb_lg_hi[s]);
                                ctx.fw.w_hi[0] = (ctx.fw.w_hi[0] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                            for k in 0..N_FW {
                                let d = K::dot_grad_i8_int(&probs_q12[s], sym, &r_hi[s][k]);
                                ctx.fw.w_hi[k + 1] = (ctx.fw.w_hi[k + 1] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                        }
                        if freq[s] <= skip_thresh {
                            unsafe {
                                K::update_i8_row_int(
                                    ctx.fw.hi0.get_unchecked_mut(slot_hi[s][0]),
                                    &probs_q12[s],
                                    sym,
                                    lr0,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi1.get_unchecked_mut(slot_hi[s][1]),
                                    &probs_q12[s],
                                    sym,
                                    lr1,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi2.get_unchecked_mut(slot_hi[s][2]),
                                    &probs_q12[s],
                                    sym,
                                    lr2,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi3.get_unchecked_mut(slot_hi[s][3]),
                                    &probs_q12[s],
                                    sym,
                                    lr3,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.hi4.get_unchecked_mut(slot_hi[s][4]),
                                    &probs_q12[s],
                                    sym,
                                    lr4,
                                );
                            }
                        }
                    }
                }
                if updated_hi {
                    bump_epoch(&mut ctx.hi_epoch, &mut ctx.cdf_cache[0..CDF_CACHE_HALF]);
                }
            }

            /* ---- LOW NIBBLE ---- */
            let mut gwl = [0i8; N_FW];
            let mut sum_gwl = 0i32;
            for k in 0..N_FW {
                gwl[k] = quant_gw(ctx.fw.w_lo[k + 1]);
                sum_gwl += gwl[k] as i32;
            }
            let w0_lo = if run_bb { relu_w(ctx.fw.w_lo[0]) } else { 0.0 };
            let active_lo = (sum_gwl > 0) || (w0_lo > 0.0);

            if !active_lo && !upd_gate {
                for s in 0..4 {
                    let xs = x[s];
                    let v = xs & (TFREQ - 1);
                    lo[s] = (v >> 8) as usize;
                    let nx = 256 * (xs >> PREC) + (v & 255);
                    x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                }
            } else {
                if !ctx5_computed {
                    for s in 0..4 {
                        ctx5[s] = compute_ctx5(h8[s], h_hi[s]);
                    }
                }
                if run_bb && !bb_h_computed {
                    let mut dummy = [0.0f32; 16];
                    for s in 0..4 {
                        let h = h8[s];
                        bb.forward_hi(
                            (h & 0xFF) as usize,
                            ((h >> 8) & 0xFF) as usize,
                            ((h >> 16) & 0xFF) as usize,
                            ((h >> 24) & 0xFF) as usize,
                            &mut bb_h[s],
                            &mut dummy,
                        );
                    }
                }

                for s in 0..4 {
                    let hi_mix = (hi[s] as u32).wrapping_mul(0x9e37_79b9);
                    slot_lo[s] = [
                        ((ctx5[s][0] as usize) << 4) | hi[s],
                        ((ctx5[s][1] ^ hi_mix) as usize) & LO1_MASK,
                        ((ctx5[s][2] ^ hi_mix) as usize) & LO2_MASK,
                        ((ctx5[s][3] ^ hi_mix) as usize) & LO3_MASK,
                        ((ctx5[s][4] ^ hi_mix) as usize) & LO4_MASK,
                    ];
                }

                let mut hit = [false; 4];
                let mut freq = [256u32; 4];

                if !active_lo {
                    for s in 0..4 {
                        let [s0, s1, s2, s3, s4] = slot_lo[s];
                        unsafe {
                            r_lo[s] = [
                                *ctx.fw.lo0.get_unchecked(s0),
                                *ctx.fw.lo1.get_unchecked(s1),
                                *ctx.fw.lo2.get_unchecked(s2),
                                *ctx.fw.lo3.get_unchecked(s3),
                                *ctx.fw.lo4.get_unchecked(s4),
                            ];
                        }
                        if run_bb {
                            bb.forward_lo(&bb_h[s], hi[s], &mut bb_lg_lo[s]);
                        }
                    }
                    probs_q12 = [[256u16; 16]; 4];
                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        lo[s] = (v >> 8) as usize;
                        let nx = 256 * (xs >> PREC) + (v & 255);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                    }
                } else {
                    if use_cache {
                        let ep = (ctx.lo_epoch as u64) << 32;
                        for s in 0..4 {
                            let [s0, s1, s2, s3, s4] = slot_lo[s];
                            let key = hash32(
                                (s0 as u32) ^ ((s1 as u32) << 12) ^ ((s2 as u32) << 20),
                            ) ^ hash32((s3 as u32) ^ ((s4 as u32) << 12));
                            let tag = ep | (key as u64);
                            let cidx = CDF_CACHE_HALF | ((key as usize) & CDF_CACHE_MASK);
                            let entry = unsafe { ctx.cdf_cache.get_unchecked_mut(cidx) };
                            if entry.tag == tag {
                                cum[s] = entry.cum;
                                hit[s] = true;
                            } else {
                                let (v0, v1, v2, v3, v4) = unsafe {
                                    (
                                        ctx.fw.lo0.get_unchecked(s0),
                                        ctx.fw.lo1.get_unchecked(s1),
                                        ctx.fw.lo2.get_unchecked(s2),
                                        ctx.fw.lo3.get_unchecked(s3),
                                        ctx.fw.lo4.get_unchecked(s4),
                                    )
                                };
                                K::mix_fw_5_i8_to_i16(
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                    v4,
                                    &gwl,
                                    &ctx.fw.bias_lo_q8,
                                    &mut m_q8[s],
                                );
                                K::softmax_quantize_i16(
                                    &m_q8[s],
                                    &mut probs_q12[s],
                                    &mut cum[s],
                                );
                                entry.tag = tag;
                                entry.cum = cum[s];
                            }
                        }
                    } else {
                        for s in 0..4 {
                            let [s0, s1, s2, s3, s4] = slot_lo[s];
                            let (v0, v1, v2, v3, v4) = unsafe {
                                (
                                    ctx.fw.lo0.get_unchecked(s0),
                                    ctx.fw.lo1.get_unchecked(s1),
                                    ctx.fw.lo2.get_unchecked(s2),
                                    ctx.fw.lo3.get_unchecked(s3),
                                    ctx.fw.lo4.get_unchecked(s4),
                                )
                            };
                            if upd_gate {
                                r_lo[s] = [*v0, *v1, *v2, *v3, *v4];
                            }
                            K::mix_fw_5_i8_to_i16(
                                v0,
                                v1,
                                v2,
                                v3,
                                v4,
                                &gwl,
                                &ctx.fw.bias_lo_q8,
                                &mut m_q8[s],
                            );
                            if run_bb {
                                bb.forward_lo(&bb_h[s], hi[s], &mut bb_lg_lo[s]);
                                add_bb_logits_q8(&mut m_q8[s], &bb_lg_lo[s], w0_lo);
                            }
                            K::softmax_quantize_i16(&m_q8[s], &mut probs_q12[s], &mut cum[s]);
                        }
                    }

                    for s in 0..4 {
                        let xs = x[s];
                        let v = xs & (TFREQ - 1);
                        let sym = K::rans_find_sym(&cum[s], v);
                        let (c, f) = unsafe {
                            let c0 = *cum[s].get_unchecked(sym) as u32;
                            let c1 = *cum[s].get_unchecked(sym + 1) as u32;
                            (c0, c1 - c0)
                        };
                        let nx = f * (xs >> PREC) + (v - c);
                        x[s] = rans_renorm_dec(nx, pay, &mut r_off[s], r_end[s]);
                        lo[s] = sym;
                        freq[s] = f;
                    }
                }

                for s in 0..4 {
                    if hit[s] && freq[s] <= skip_thresh {
                        let [s0, s1, s2, s3, s4] = slot_lo[s];
                        let (v0, v1, v2, v3, v4) = unsafe {
                            (
                                ctx.fw.lo0.get_unchecked(s0),
                                ctx.fw.lo1.get_unchecked(s1),
                                ctx.fw.lo2.get_unchecked(s2),
                                ctx.fw.lo3.get_unchecked(s3),
                                ctx.fw.lo4.get_unchecked(s4),
                            )
                        };
                        let mut ms_q8 = [0i16; 16];
                        K::mix_fw_5_i8_to_i16(
                            v0,
                            v1,
                            v2,
                            v3,
                            v4,
                            &gwl,
                            &ctx.fw.bias_lo_q8,
                            &mut ms_q8,
                        );
                        let mut dummy_cum = [0u16; 17];
                        K::softmax_quantize_i16(&ms_q8, &mut probs_q12[s], &mut dummy_cum);
                    }
                }

                let lrg = if t < 64 { LR_GATE } else { LR_GATE * 2.0 };
                let mut updated_lo = false;
                for s in 0..4 {
                    if freq[s] <= skip_thresh || upd_gate {
                        updated_lo = true;
                        let sym = lo[s];
                        if active_lo {
                            K::update_bias_row_int(
                                &mut ctx.fw.bias_lo_q8,
                                &probs_q12[s],
                                sym,
                                LR_BIAS_Q8,
                            );
                        }
                        if upd_gate {
                            if run_bb {
                                let d = dot_grad_f32_q12(&probs_q12[s], sym, &bb_lg_lo[s]);
                                ctx.fw.w_lo[0] = (ctx.fw.w_lo[0] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                            for k in 0..N_FW {
                                let d = K::dot_grad_i8_int(&probs_q12[s], sym, &r_lo[s][k]);
                                ctx.fw.w_lo[k + 1] = (ctx.fw.w_lo[k + 1] * (1.0 - WD_GATE)
                                    - lrg * d
                                    - L1_GATE)
                                    .clamp(-0.30, 3.125);
                            }
                        }
                        if freq[s] <= skip_thresh {
                            unsafe {
                                K::update_i8_row_int(
                                    ctx.fw.lo0.get_unchecked_mut(slot_lo[s][0]),
                                    &probs_q12[s],
                                    sym,
                                    lr0,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo1.get_unchecked_mut(slot_lo[s][1]),
                                    &probs_q12[s],
                                    sym,
                                    lr1,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo2.get_unchecked_mut(slot_lo[s][2]),
                                    &probs_q12[s],
                                    sym,
                                    lr2,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo3.get_unchecked_mut(slot_lo[s][3]),
                                    &probs_q12[s],
                                    sym,
                                    lr3,
                                );
                                K::update_i8_row_int(
                                    ctx.fw.lo4.get_unchecked_mut(slot_lo[s][4]),
                                    &probs_q12[s],
                                    sym,
                                    lr4,
                                );
                            }
                        }
                    }
                }
                if updated_lo {
                    bump_epoch(
                        &mut ctx.lo_epoch,
                        &mut ctx.cdf_cache[CDF_CACHE_HALF..CDF_CACHE_SIZE],
                    );
                }
            }

            for s in 0..4 {
                let bv = ((hi[s] << 4) | lo[s]) as u8;
                unsafe { *out.get_unchecked_mut(s * l + t) = bv };
                h_hi[s] = (h_hi[s] << 8) | (h8[s] >> 56);
                h8[s] = (h8[s] << 8) | (bv as u64);
            }
        }

        sc_start += SC_STEPS;
    }

    Ok(())
}

/* ============================== Tier Dispatch ============================== */

pub(crate) fn compress_block_with_ctx(
    bb: &Model,
    ctx: &mut WorkerContext,
    data: &[u8],
    out: &mut Vec<u8>,
    tier: NeuralTier,
) {
    match tier {
        NeuralTier::Fast => compress_block_fast(bb, ctx, data, out),
        NeuralTier::Balanced => {
            compress_block_5layer(bb, ctx, data, out, BALANCED_SKIP_THRESH, BALANCED_BB_WARMUP)
        }
        NeuralTier::MaxRatio => {
            compress_block_5layer(bb, ctx, data, out, MAXRATIO_SKIP_THRESH, MAXRATIO_BB_WARMUP)
        }
    }
}

pub(crate) fn decompress_block_with_ctx(
    bb: &Model,
    ctx: &mut WorkerContext,
    pay: &[u8],
    out_len: usize,
    out: &mut [u8],
    tier: NeuralTier,
) -> Result<(), String> {
    match tier {
        NeuralTier::Fast => decompress_block_fast(bb, ctx, pay, out_len, out),
        NeuralTier::Balanced => decompress_block_5layer(
            bb,
            ctx,
            pay,
            out_len,
            out,
            BALANCED_SKIP_THRESH,
            BALANCED_BB_WARMUP,
        ),
        NeuralTier::MaxRatio => decompress_block_5layer(
            bb,
            ctx,
            pay,
            out_len,
            out,
            MAXRATIO_SKIP_THRESH,
            MAXRATIO_BB_WARMUP,
        ),
    }
}

/* ============================== Parallel Block Helpers ============================== */

pub(crate) fn resolve_threads(requested: usize, n_jobs: usize) -> usize {
    if n_jobs <= 1 {
        return 1;
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let target = if requested == 0 { avail } else { requested };
    target.max(1).min(n_jobs)
}

pub(crate) fn compress_blocks_parallel(
    model: &Model,
    src: &[u8],
    opts: &CompressOptions,
    reuse_ctx: Option<&mut WorkerContext>,
) -> (Vec<Vec<u8>>, usize, NeuralTier) {
    let tier = NeuralTier::from_level(opts.level);
    let block_size = block_size_for_len(src.len(), opts.threads);
    if src.is_empty() {
        return (Vec::new(), block_size, tier);
    }
    let n_blocks = src.len().div_ceil(block_size);
    let nt = resolve_threads(opts.threads, n_blocks);

    if nt <= 1 {
        let mut owned_ctx;
        let ctx = match reuse_ctx {
            Some(c) => c,
            None => {
                owned_ctx = WorkerContext::new_for_tier(tier);
                &mut owned_ctx
            }
        };
        let mut blocks = Vec::with_capacity(n_blocks);
        for b in 0..n_blocks {
            let start = b * block_size;
            let end = (start + block_size).min(src.len());
            let mut buf = Vec::new();
            compress_block_with_ctx(model, ctx, &src[start..end], &mut buf, tier);
            blocks.push(buf);
        }
        return (blocks, block_size, tier);
    }

    let next_block = AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Vec<u8>>> = (0..n_blocks)
        .map(|_| std::sync::Mutex::new(Vec::new()))
        .collect();

    std::thread::scope(|scope| {
        for _ in 0..nt {
            let next_ref = &next_block;
            let results_ref = &results;
            scope.spawn(move || {
                let mut local_ctx = WorkerContext::new_for_tier(tier);
                loop {
                    let b = next_ref.fetch_add(1, Ordering::Relaxed);
                    if b >= n_blocks {
                        break;
                    }
                    let start = b * block_size;
                    let end = (start + block_size).min(src.len());
                    let mut buf = Vec::new();
                    compress_block_with_ctx(
                        model,
                        &mut local_ctx,
                        &src[start..end],
                        &mut buf,
                        tier,
                    );
                    *results_ref[b].lock().unwrap() = buf;
                }
            });
        }
    });

    let blocks = results
        .into_iter()
        .map(|m| m.into_inner().unwrap())
        .collect();
    (blocks, block_size, tier)
}

/* ============================== Public LPZF Frame API ============================== */

/// Returns a safe upper bound on the compressed LPZF frame size for `src_len` input bytes.
pub fn compress_bound(src_len: usize) -> usize {
    let n_blocks = if src_len == 0 {
        0
    } else {
        src_len.div_ceil(BLOCK_SIZE_MIN)
    };
    LPZF_HEADER_LEN
        .saturating_add(n_blocks.saturating_mul(512))
        .saturating_add(src_len.saturating_mul(2))
        .saturating_add(1024)
}

/// Reads the original uncompressed size from an LPZF frame header without decompressing.
pub fn frame_content_size(src: &[u8]) -> Option<u64> {
    if src.len() < LPZF_HEADER_LEN
        || &src[0..4] != LPZF_MAGIC
        || (src[4] != 1 && src[4] != crate::hybrid::LPZF_VERSION_HYBRID)
    {
        return None;
    }
    Some(u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]))
}

/// Compresses `src` into a standalone LPZF frame (v2 hybrid 5 MiB cache by default, or v1 pure neural).
pub fn compress_frame(
    model: &Model,
    src: &[u8],
    opts: &CompressOptions,
) -> Result<Vec<u8>, String> {
    if opts.hybrid {
        return crate::hybrid::compress_hybrid_frame(model, src, opts);
    }
    let (blocks, block_size, tier) = compress_blocks_parallel(model, src, opts, None);
    Ok(assemble_lpzf_frame(src, &blocks, block_size, tier))
}

/// Compresses `src` into an LPZF frame, reusing `ctx` when running single-threaded pure neural.
pub fn compress_frame_with_ctx(
    model: &Model,
    ctx: &mut WorkerContext,
    src: &[u8],
    opts: &CompressOptions,
) -> Result<Vec<u8>, String> {
    if opts.hybrid {
        return crate::hybrid::compress_hybrid_frame(model, src, opts);
    }
    let (blocks, block_size, tier) = compress_blocks_parallel(model, src, opts, Some(ctx));
    Ok(assemble_lpzf_frame(src, &blocks, block_size, tier))
}

fn assemble_lpzf_frame(
    src: &[u8],
    blocks: &[Vec<u8>],
    block_size: usize,
    tier: NeuralTier,
) -> Vec<u8> {
    let n_blocks = blocks.len();
    let payload_total: usize = blocks.iter().map(|b| b.len()).sum();
    let total_len = LPZF_HEADER_LEN + n_blocks * 8 + payload_total;

    // flags: upper nibble = block_size code (1=32K, 2=64K, 3=128K, 4=256K),
    //        lower 2 bits = neural tier (0=Fast, 1=Balanced, 2=MaxRatio).
    let flags: u8 = (block_size_to_code(block_size) << 4) | ((tier as u8) & 0x03);

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(LPZF_MAGIC);
    out.push(1u8); // ver = 1
    out.push(flags);
    out.extend_from_slice(&0u16.to_le_bytes()); // rsv = 0
    out.extend_from_slice(&(src.len() as u64).to_le_bytes());
    out.extend_from_slice(&crc32(src).to_le_bytes());
    out.extend_from_slice(&(n_blocks as u32).to_le_bytes());

    let mut rel_off = (LPZF_HEADER_LEN + n_blocks * 8) as u32;
    for b in blocks {
        out.extend_from_slice(&rel_off.to_le_bytes());
        out.extend_from_slice(&(b.len() as u32).to_le_bytes());
        rel_off = rel_off.wrapping_add(b.len() as u32);
    }
    for b in blocks {
        out.extend_from_slice(b);
    }
    out
}

/// Decompresses a standalone LPZF v1 frame.
pub fn decompress_frame(model: &Model, src: &[u8]) -> Result<Vec<u8>, String> {
    let mut ctx = WorkerContext::new();
    decompress_frame_with_ctx(model, &mut ctx, src)
}

/// Decompresses a standalone LPZF v1 frame, reusing `ctx` for single-block frames.
pub fn decompress_frame_with_ctx(
    model: &Model,
    ctx: &mut WorkerContext,
    src: &[u8],
) -> Result<Vec<u8>, String> {
    if src.len() < LPZF_HEADER_LEN || &src[0..4] != LPZF_MAGIC {
        return Err("not an LPZF frame".to_string());
    }
    if src[4] == crate::hybrid::LPZF_VERSION_HYBRID {
        return crate::hybrid::decompress_hybrid_frame(model, src);
    }
    if src[4] != 1 {
        return Err(format!("unsupported LPZF version: {}", src[4]));
    }

    let flags = src[5];
    let orig_size = u64::from_le_bytes([
        src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15],
    ]) as usize;
    let expected_crc = u32::from_le_bytes([src[16], src[17], src[18], src[19]]);
    let n_blocks = u32::from_le_bytes([src[20], src[21], src[22], src[23]]) as usize;

    let bs_code = (flags >> 4) & 0x0F;
    let (block_size, tier) = if bs_code == 0 {
        // Backward-compatible legacy LPZF v1 frame (flags == 0): 5-layer Balanced + legacy block size.
        (legacy_block_size_for_len(orig_size), NeuralTier::Balanced)
    } else {
        let bs = block_size_from_code(bs_code)
            .ok_or_else(|| format!("invalid LPZF block size code: {bs_code}"))?;
        let t = NeuralTier::from_u8(flags & 0x03)?;
        (bs, t)
    };

    if orig_size == 0 {
        if n_blocks != 0 {
            return Err("empty LPZF frame has non-zero block count".to_string());
        }
        if crc32(&[]) != expected_crc {
            return Err("LPZF CRC32 mismatch".to_string());
        }
        return Ok(Vec::new());
    }

    let expected_blocks = orig_size.div_ceil(block_size);
    if n_blocks != expected_blocks {
        return Err(format!(
            "LPZF block count mismatch: got {n_blocks}, expected {expected_blocks}"
        ));
    }

    let table_end = LPZF_HEADER_LEN
        .checked_add(n_blocks.checked_mul(8).ok_or("block table overflow")?)
        .ok_or("block table overflow")?;
    if table_end > src.len() {
        return Err("LPZF frame truncated in block table".to_string());
    }

    let mut specs: Vec<(usize, usize, usize)> = Vec::with_capacity(n_blocks);
    for b in 0..n_blocks {
        let toff = LPZF_HEADER_LEN + b * 8;
        let rel_off = u32::from_le_bytes([src[toff], src[toff + 1], src[toff + 2], src[toff + 3]])
            as usize;
        let blen = u32::from_le_bytes([
            src[toff + 4],
            src[toff + 5],
            src[toff + 6],
            src[toff + 7],
        ]) as usize;
        let bend = rel_off
            .checked_add(blen)
            .ok_or("LPZF block offset overflow")?;
        if rel_off < table_end || bend > src.len() {
            return Err("LPZF block payload out of bounds".to_string());
        }
        let bout = if b == n_blocks - 1 {
            orig_size - b * block_size
        } else {
            block_size
        };
        specs.push((rel_off, blen, bout));
    }

    let mut out = vec![0u8; orig_size];
    let nt = resolve_threads(0, n_blocks);

    if nt <= 1 {
        for (b, &(rel_off, blen, bout)) in specs.iter().enumerate() {
            let dst_slice = &mut out[b * block_size..b * block_size + bout];
            decompress_block_with_ctx(
                model,
                ctx,
                &src[rel_off..rel_off + blen],
                bout,
                dst_slice,
                tier,
            )?;
        }
    } else {
        let mut chunks: Vec<&mut [u8]> = out.chunks_mut(block_size).collect();
        let jobs: Vec<(&[u8], usize, &mut [u8])> = specs
            .iter()
            .zip(chunks.iter_mut())
            .map(|(&(rel_off, blen, bout), dst)| (&src[rel_off..rel_off + blen], bout, &mut **dst))
            .collect();

        let next_job = AtomicUsize::new(0);
        let first_err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        let jobs_mutex: Vec<std::sync::Mutex<Option<(&[u8], usize, &mut [u8])>>> =
            jobs.into_iter().map(|j| std::sync::Mutex::new(Some(j))).collect();

        std::thread::scope(|scope| {
            for _ in 0..nt {
                let next_ref = &next_job;
                let jobs_ref = &jobs_mutex;
                let err_ref = &first_err;
                scope.spawn(move || {
                    let mut local_ctx = WorkerContext::new_for_tier(tier);
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= jobs_ref.len() {
                            break;
                        }
                        if err_ref.lock().unwrap().is_some() {
                            break;
                        }
                        let (pay, bout, dst) = jobs_ref[idx].lock().unwrap().take().unwrap();
                        if let Err(e) =
                            decompress_block_with_ctx(model, &mut local_ctx, pay, bout, dst, tier)
                        {
                            let mut guard = err_ref.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(e);
                            }
                            break;
                        }
                    }
                });
            }
        });

        if let Some(e) = first_err.into_inner().unwrap() {
            return Err(e);
        }
    }

    let actual_crc = crc32(&out);
    if actual_crc != expected_crc {
        return Err(format!(
            "LPZF CRC32 mismatch: expected {expected_crc:#010x}, got {actual_crc:#010x}"
        ));
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sizing_saturates_cores() {
        assert_eq!(block_size_for_len(4096, 12), BLOCK_SIZE);
        assert_eq!(block_size_for_len(65536, 12), BLOCK_SIZE);
        assert_eq!(block_size_for_len(256 * 1024, 12), BLOCK_SIZE_MIN);
        assert_eq!(block_size_for_len(1024 * 1024, 12), BLOCK_SIZE_MIN);
        assert_eq!(block_size_for_len(4 * 1024 * 1024, 12), BLOCK_SIZE_MED);
        assert_eq!(block_size_for_len(16 * 1024 * 1024, 12), BLOCK_SIZE_MED);
    }

    #[test]
    fn roundtrip_all_tiers_and_cdf_cache() {
        let model = Model::default_embedded();
        // Mix of high-confidence repetitive runs (exercises CDF cache hits) + pseudo-random bytes.
        let mut payload = Vec::with_capacity(200_000);
        for i in 0..4000u32 {
            payload.extend_from_slice(b"{\"key\":\"telemetry\",\"status\":\"ok\",\"val\":");
            payload.extend_from_slice(&i.to_le_bytes());
            payload.extend_from_slice(b"}\n");
        }
        for i in 0..16_384u32 {
            let v = i.wrapping_mul(2654435761) >> 24;
            payload.push(v as u8);
        }

        let mut ctx = WorkerContext::new();
        for level in [1, 3, 6, 15] {
            for hybrid in [false, true] {
                let opts = CompressOptions {
                    level,
                    threads: 4,
                    backend: Backend::Auto,
                    hybrid,
                };
                let compressed = compress_frame_with_ctx(model, &mut ctx, &payload, &opts)
                    .expect("compress_frame_with_ctx failed");
                let decoded = decompress_frame_with_ctx(model, &mut ctx, &compressed)
                    .expect("decompress_frame_with_ctx failed");
                assert_eq!(
                    decoded, payload,
                    "round-trip mismatch at level {level} hybrid={hybrid}"
                );
            }
        }
    }

    #[test]
    fn roundtrip_empty_and_tiny() {
        let model = Model::default_embedded();
        for data in [&[][..], b"a", b"ab", b"abc", b"abcd", b"hello world!"] {
            for level in [1, 5, 12] {
                for hybrid in [false, true] {
                    let opts = CompressOptions {
                        level,
                        threads: 1,
                        backend: Backend::Auto,
                        hybrid,
                    };
                    let c = compress_frame(model, data, &opts).unwrap();
                    let d = decompress_frame(model, &c).unwrap();
                    assert_eq!(d, data);
                }
            }
        }
    }

    #[test]
    fn crc32_hardware_and_slice4_parity() {
        fn crc32_ref(data: &[u8]) -> u32 {
            let mut c = 0xFFFF_FFFFu32;
            for &b in data {
                c = CRC32_TABLE[((c ^ (b as u32)) & 0xFF) as usize] ^ (c >> 8);
            }
            c ^ 0xFFFF_FFFF
        }

        // Standard IEEE 802.3 check vector
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32_slice4_init(0xFFFF_FFFF, b"123456789") ^ 0xFFFF_FFFF, 0xCBF4_3926);

        let mut buf = vec![0u8; 4096];
        let mut s = 0x1234_5678u32;
        for b in &mut buf {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8;
        }

        for len in 0..=512 {
            let expected = crc32_ref(&buf[..len]);
            assert_eq!(crc32(&buf[..len]), expected, "crc32 mismatch at len={len}");
            assert_eq!(
                crc32_slice4_init(0xFFFF_FFFF, &buf[..len]) ^ 0xFFFF_FFFF,
                expected,
                "crc32_slice4 mismatch at len={len}"
            );
        }
        // Unaligned slices + large buffer
        for off in 0..16 {
            let slice = &buf[off..off + 1025];
            assert_eq!(crc32(slice), crc32_ref(slice), "crc32 mismatch at off={off}");
        }
        assert_eq!(crc32(&buf), crc32_ref(&buf));
    }
}
