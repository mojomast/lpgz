//! SIMD-accelerated neural and rANS primitives with bit-identical cross-platform math.
//!
//! Backends:
//! - `aarch64`: ARM64 NEON (`std::arch::aarch64`)
//! - `x86_64`: Runtime-dispatched AVX2 / SSE4.1 (`std::arch::x86_64`)
//! - Fallback: 100% portable deterministic scalar (`scalar.rs`)
//!
//! All three backends execute identical IEEE-754 f32 operations (no FMA divergence,
//! identical tree-reduction order, identical ties-to-even rounding) so compressed
//! frames and containers are bit-for-bit portable across every CPU architecture.

pub(crate) mod scalar;

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon;

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86;

use crate::model::Model;

/// Zero-sized dispatch trait for hot-loop SIMD kernels so x86_64 block loops can hoist
/// `is_x86_feature_detected!("avx2")` once per block and inline every AVX2 kernel directly.
pub(crate) trait SimdKernel {
    fn mix_fw_3_i8_to_i16(
        r0: &[i8; 16],
        r1: &[i8; 16],
        r2: &[i8; 16],
        gw: &[i8; 3],
        bias_q8: &[i16; 16],
        out_q8: &mut [i16; 16],
    );
    fn mix_fw_5_i8_to_i16(
        r0: &[i8; 16],
        r1: &[i8; 16],
        r2: &[i8; 16],
        r3: &[i8; 16],
        r4: &[i8; 16],
        gw: &[i8; 5],
        bias_q8: &[i16; 16],
        out_q8: &mut [i16; 16],
    );
    fn softmax_quantize_i16(
        logits_q8: &[i16; 16],
        probs_q12: &mut [u16; 16],
        cum: &mut [u16; 17],
    );
    fn rans_find_sym(cum: &[u16; 17], v: u32) -> usize;
    fn update_i8_row_int(row: &mut [i8; 16], probs_q12: &[u16; 16], sym: usize, lr_q4: i16);
    fn update_bias_row_int(
        bias_q8: &mut [i16; 16],
        probs_q12: &[u16; 16],
        sym: usize,
        lr_bias_q8: i16,
    );
    fn dot_grad_i8_int(probs_q12: &[u16; 16], sym: usize, row: &[i8; 16]) -> f32;
}

/// Default architecture kernel (compile-time NEON on AArch64, runtime dispatch on x86_64, scalar elsewhere).
pub(crate) struct DefaultKernel;

impl SimdKernel for DefaultKernel {
    #[inline(always)]
    fn mix_fw_3_i8_to_i16(
        r0: &[i8; 16],
        r1: &[i8; 16],
        r2: &[i8; 16],
        gw: &[i8; 3],
        bias_q8: &[i16; 16],
        out_q8: &mut [i16; 16],
    ) {
        mix_fw_3_i8_to_i16(r0, r1, r2, gw, bias_q8, out_q8)
    }

    #[inline(always)]
    fn mix_fw_5_i8_to_i16(
        r0: &[i8; 16],
        r1: &[i8; 16],
        r2: &[i8; 16],
        r3: &[i8; 16],
        r4: &[i8; 16],
        gw: &[i8; 5],
        bias_q8: &[i16; 16],
        out_q8: &mut [i16; 16],
    ) {
        mix_fw_5_i8_to_i16(r0, r1, r2, r3, r4, gw, bias_q8, out_q8)
    }

    #[inline(always)]
    fn softmax_quantize_i16(
        logits_q8: &[i16; 16],
        probs_q12: &mut [u16; 16],
        cum: &mut [u16; 17],
    ) {
        softmax_quantize_i16(logits_q8, probs_q12, cum)
    }

    #[inline(always)]
    fn rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
        rans_find_sym(cum, v)
    }

    #[inline(always)]
    fn update_i8_row_int(row: &mut [i8; 16], probs_q12: &[u16; 16], sym: usize, lr_q4: i16) {
        update_i8_row_int(row, probs_q12, sym, lr_q4)
    }

    #[inline(always)]
    fn update_bias_row_int(
        bias_q8: &mut [i16; 16],
        probs_q12: &[u16; 16],
        sym: usize,
        lr_bias_q8: i16,
    ) {
        update_bias_row_int(bias_q8, probs_q12, sym, lr_bias_q8)
    }

    #[inline(always)]
    fn dot_grad_i8_int(probs_q12: &[u16; 16], sym: usize, row: &[i8; 16]) -> f32 {
        dot_grad_i8_int(probs_q12, sym, row)
    }
}

/// Mixes 5 INT8 fast-weight rows (16 elements each) with gate weights `gw` (0..=50),
/// scales by 1/256, and adds `bias`.
#[allow(dead_code)]
#[inline]
pub(crate) fn mix_fw_5_i8_to_f32(
    rows: [&[i8; 16]; 5],
    gw: [i8; 5],
    bias: &[f32; 16],
) -> [f32; 16] {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on all AArch64 targets.
        unsafe { neon::mix_fw_5_i8_to_f32(rows, gw, bias) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::mix_fw_5_i8_to_f32(rows, gw, bias)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::mix_fw_5_i8_to_f32(rows, gw, bias)
    }
}

/// Computes `dst[i] = dst[i] + src[i] * w` for `i in 0..16`.
#[allow(dead_code)]
#[inline]
pub(crate) fn add_scaled_16(dst: &mut [f32; 16], src: &[f32; 16], w: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::add_scaled_16(dst, src, w) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::add_scaled_16(dst, src, w)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::add_scaled_16(dst, src, w)
    }
}

/// Forward pass of the pretrained NSLM0001 backbone for the high nibble.
#[inline]
pub(crate) fn backbone_forward_hi(
    m: &Model,
    p1: usize,
    p2: usize,
    p3: usize,
    p4: usize,
    h_out: &mut [f32; 32],
    lg_hi: &mut [f32; 16],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::backbone_forward_hi(m, p1, p2, p3, p4, h_out, lg_hi) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::backbone_forward_hi(m, p1, p2, p3, p4, h_out, lg_hi)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::backbone_forward_hi(m, p1, p2, p3, p4, h_out, lg_hi)
    }
}

/// Forward pass of the pretrained NSLM0001 backbone for the low nibble.
#[inline]
pub(crate) fn backbone_forward_lo(
    m: &Model,
    h_in: &[f32; 32],
    hi: usize,
    lg_lo: &mut [f32; 16],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::backbone_forward_lo(m, h_in, hi, lg_lo) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::backbone_forward_lo(m, h_in, hi, lg_lo)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::backbone_forward_lo(m, h_in, hi, lg_lo)
    }
}

/// Fast softmax + quantization to PREC=12 (TFREQ=4096) cumulative frequency table.
#[allow(dead_code)]
#[inline]
pub(crate) fn softmax_quantize(logits: &[f32; 16], probs: &mut [f32; 16], cum: &mut [u16; 17]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::softmax_quantize(logits, probs, cum) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::softmax_quantize(logits, probs, cum)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::softmax_quantize(logits, probs, cum)
    }
}

/// Branchless rANS symbol lookup: returns `sym in 0..16` such that `cum[sym] <= v < cum[sym+1]`.
#[inline]
pub(crate) fn rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::rans_find_sym(cum, v) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::rans_find_sym(cum, v)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::rans_find_sym(cum, v)
    }
}

/// 16-element dot product of two f32 vectors using fixed tree-reduction order.
#[allow(dead_code)]
#[inline]
pub(crate) fn dot_f32_16(g: &[f32; 16], l: &[f32; 16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dot_f32_16(g, l) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::dot_f32_16(g, l)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::dot_f32_16(g, l)
    }
}

/// 16-element dot product of an f32 gradient vector and an INT8 Q3.4 row (scaled by 1/16).
#[allow(dead_code)]
#[inline]
pub(crate) fn dot_f32_i8_16(g: &[f32; 16], v: &[i8; 16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dot_f32_i8_16(g, v) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::dot_f32_i8_16(g, v)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::dot_f32_i8_16(g, v)
    }
}

/// Online-SGD update of a 16-element INT8 fast-weight row with ties-to-even rounding and saturation.
#[allow(dead_code)]
#[inline]
pub(crate) fn update_i8_row(row: &mut [i8; 16], g: &[f32; 16], lr_q: f32, decay: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::update_i8_row(row, g, lr_q, decay) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::update_i8_row(row, g, lr_q, decay)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::update_i8_row(row, g, lr_q, decay)
    }
}

/// Online-SGD update of a 16-element f32 bias vector.
#[allow(dead_code)]
#[inline]
pub(crate) fn update_bias_row(row: &mut [f32; 16], g: &[f32; 16], lr: f32, decay: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::update_bias_row(row, g, lr, decay) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::update_bias_row(row, g, lr, decay)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::update_bias_row(row, g, lr, decay)
    }
}

/* ==================== Pure-Integer / Fixed-Point 16-Lane Dispatch ==================== */

/// Pure-integer 3-row INT8 fast-weight mix to Q8 INT16 logits:
/// `out_q8[i] = bias_q8[i].saturating_add((r0[i]*gw[0] + r1[i]*gw[1] + r2[i]*gw[2]) >> 1)`.
#[inline]
pub(crate) fn mix_fw_3_i8_to_i16(
    r0: &[i8; 16],
    r1: &[i8; 16],
    r2: &[i8; 16],
    gw: &[i8; 3],
    bias_q8: &[i16; 16],
    out_q8: &mut [i16; 16],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::mix_fw_3_i8_to_i16(r0, r1, r2, gw, bias_q8, out_q8) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::mix_fw_3_i8_to_i16(r0, r1, r2, gw, bias_q8, out_q8)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::mix_fw_3_i8_to_i16(r0, r1, r2, gw, bias_q8, out_q8)
    }
}

/// Pure-integer 5-row INT8 fast-weight mix to Q8 INT16 logits:
/// `out_q8[i] = bias_q8[i].saturating_add((sum_{k=0..5} r_k[i]*gw[k]) >> 1)`.
#[inline]
pub(crate) fn mix_fw_5_i8_to_i16(
    r0: &[i8; 16],
    r1: &[i8; 16],
    r2: &[i8; 16],
    r3: &[i8; 16],
    r4: &[i8; 16],
    gw: &[i8; 5],
    bias_q8: &[i16; 16],
    out_q8: &mut [i16; 16],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::mix_fw_5_i8_to_i16(r0, r1, r2, r3, r4, gw, bias_q8, out_q8) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::mix_fw_5_i8_to_i16(r0, r1, r2, r3, r4, gw, bias_q8, out_q8)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::mix_fw_5_i8_to_i16(r0, r1, r2, r3, r4, gw, bias_q8, out_q8)
    }
}

/// Pure-integer 16-way softmax + PREC=12 (TFREQ=4096) cumulative frequency table quantization.
/// Outputs `probs_q12[i] in [1, 4096]` and strictly increasing `cum` with `cum[0] == 0, cum[16] == 4096`.
#[inline]
pub(crate) fn softmax_quantize_i16(
    logits_q8: &[i16; 16],
    probs_q12: &mut [u16; 16],
    cum: &mut [u16; 17],
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::softmax_quantize_i16(logits_q8, probs_q12, cum) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::softmax_quantize_i16(logits_q8, probs_q12, cum)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::softmax_quantize_i16(logits_q8, probs_q12, cum)
    }
}

/// Pure-integer online cross-entropy SGD update for a 16-element INT8 fast-weight row.
#[inline]
pub(crate) fn update_i8_row_int(
    row: &mut [i8; 16],
    probs_q12: &[u16; 16],
    sym: usize,
    lr_q4: i16,
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::update_i8_row_int(row, probs_q12, sym, lr_q4) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::update_i8_row_int(row, probs_q12, sym, lr_q4)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::update_i8_row_int(row, probs_q12, sym, lr_q4)
    }
}

/// Pure-integer online cross-entropy SGD update for a 16-element Q8 INT16 bias row.
#[inline]
pub(crate) fn update_bias_row_int(
    bias_q8: &mut [i16; 16],
    probs_q12: &[u16; 16],
    sym: usize,
    lr_bias_q8: i16,
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::update_bias_row_int(bias_q8, probs_q12, sym, lr_bias_q8) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::update_bias_row_int(bias_q8, probs_q12, sym, lr_bias_q8)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::update_bias_row_int(bias_q8, probs_q12, sym, lr_bias_q8)
    }
}

/// Pure-integer dot product of Q12 cross-entropy gradient and an INT8 fast-weight row.
#[inline]
pub(crate) fn dot_grad_i8_int(probs_q12: &[u16; 16], sym: usize, row: &[i8; 16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { neon::dot_grad_i8_int(probs_q12, sym, row) }
    }
    #[cfg(target_arch = "x86_64")]
    {
        x86::dot_grad_i8_int(probs_q12, sym, row)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar::dot_grad_i8_int(probs_q12, sym, row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct XorShift64(u64);

    impl XorShift64 {
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }

        fn next_i8(&mut self) -> i8 {
            self.next_u64() as i8
        }

        fn next_i16(&mut self) -> i16 {
            self.next_u64() as i16
        }

        fn fill_i8_16(&mut self) -> [i8; 16] {
            let mut a = [0i8; 16];
            for v in &mut a {
                *v = self.next_i8();
            }
            a
        }

        fn fill_i16_16(&mut self) -> [i16; 16] {
            let mut a = [0i16; 16];
            for v in &mut a {
                *v = self.next_i16();
            }
            a
        }
    }

    #[test]
    fn parity_mix_fw_3_i8_to_i16() {
        let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
        for _ in 0..10_000 {
            let r0 = rng.fill_i8_16();
            let r1 = rng.fill_i8_16();
            let r2 = rng.fill_i8_16();
            let gw = [rng.next_i8(), rng.next_i8(), rng.next_i8()];
            let bias = rng.fill_i16_16();

            let mut out_scalar = [0i16; 16];
            let mut out_simd = [0i16; 16];
            scalar::mix_fw_3_i8_to_i16(&r0, &r1, &r2, &gw, &bias, &mut out_scalar);
            mix_fw_3_i8_to_i16(&r0, &r1, &r2, &gw, &bias, &mut out_simd);
            assert_eq!(out_simd, out_scalar);
        }
    }

    #[test]
    fn parity_mix_fw_5_i8_to_i16() {
        let mut rng = XorShift64(0xD1B5_4A32_D192_ED03);
        for _ in 0..10_000 {
            let r0 = rng.fill_i8_16();
            let r1 = rng.fill_i8_16();
            let r2 = rng.fill_i8_16();
            let r3 = rng.fill_i8_16();
            let r4 = rng.fill_i8_16();
            let gw = [
                rng.next_i8(),
                rng.next_i8(),
                rng.next_i8(),
                rng.next_i8(),
                rng.next_i8(),
            ];
            let bias = rng.fill_i16_16();

            let mut out_scalar = [0i16; 16];
            let mut out_simd = [0i16; 16];
            scalar::mix_fw_5_i8_to_i16(&r0, &r1, &r2, &r3, &r4, &gw, &bias, &mut out_scalar);
            mix_fw_5_i8_to_i16(&r0, &r1, &r2, &r3, &r4, &gw, &bias, &mut out_simd);
            assert_eq!(out_simd, out_scalar);
        }
    }

    #[test]
    fn parity_and_invariants_softmax_quantize_i16() {
        let mut rng = XorShift64(0xA076_1D64_78BD_642F);

        // Edge cases first: all-equal, extremes, single hot peak.
        let edge_cases: [[i16; 16]; 4] = [
            [0; 16],
            [i16::MIN; 16],
            [i16::MAX; 16],
            [
                i16::MAX,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
                i16::MIN,
            ],
        ];

        for logits in edge_cases {
            let mut p_scalar = [0u16; 16];
            let mut c_scalar = [0u16; 17];
            let mut p_simd = [0u16; 16];
            let mut c_simd = [0u16; 17];
            scalar::softmax_quantize_i16(&logits, &mut p_scalar, &mut c_scalar);
            softmax_quantize_i16(&logits, &mut p_simd, &mut c_simd);
            assert_eq!(p_simd, p_scalar);
            assert_eq!(c_simd, c_scalar);
            assert_eq!(c_simd[0], 0);
            assert_eq!(c_simd[16], 4096);
            for i in 0..16 {
                assert!(c_simd[i + 1] > c_simd[i]);
                assert!((1..=4096).contains(&p_simd[i]));
            }
        }

        for iter in 0..10_000 {
            let mut logits = rng.fill_i16_16();
            // Mix realistic Q8 logit range (-2048..=2047) with full i16 range.
            if iter % 2 == 0 {
                for x in &mut logits {
                    *x >>= 4;
                }
            }
            let mut p_scalar = [0u16; 16];
            let mut c_scalar = [0u16; 17];
            let mut p_simd = [0u16; 16];
            let mut c_simd = [0u16; 17];

            scalar::softmax_quantize_i16(&logits, &mut p_scalar, &mut c_scalar);
            softmax_quantize_i16(&logits, &mut p_simd, &mut c_simd);

            assert_eq!(p_simd, p_scalar);
            assert_eq!(c_simd, c_scalar);
            assert_eq!(c_simd[0], 0);
            assert_eq!(c_simd[16], 4096);
            for i in 0..16 {
                assert!(c_simd[i + 1] > c_simd[i]);
                assert!((1..=4096).contains(&p_simd[i]));
            }
        }
    }

    #[test]
    fn parity_update_i8_row_int() {
        let mut rng = XorShift64(0xE703_7ED1_A0B4_28DB);
        for iter in 0..10_000 {
            let row_init = rng.fill_i8_16();
            let mut probs = [0u16; 16];
            if iter % 2 == 0 {
                let logits = rng.fill_i16_16();
                let mut cum = [0u16; 17];
                softmax_quantize_i16(&logits, &mut probs, &mut cum);
            } else {
                for p in &mut probs {
                    *p = 1 + (rng.next_u64() as u16 % 4096);
                }
            }
            let sym = (rng.next_u64() as usize) & 15;
            let lr_q4 = if iter % 3 == 0 {
                rng.next_i16()
            } else {
                (rng.next_u64() as i16) & 63
            };

            let mut row_scalar = row_init;
            let mut row_simd = row_init;
            scalar::update_i8_row_int(&mut row_scalar, &probs, sym, lr_q4);
            update_i8_row_int(&mut row_simd, &probs, sym, lr_q4);
            assert_eq!(row_simd, row_scalar);
            for &v in &row_simd {
                assert!(v >= -127);
            }
        }
    }

    #[test]
    fn parity_update_bias_row_int() {
        let mut rng = XorShift64(0x517C_C1B7_2722_0A95);
        for iter in 0..10_000 {
            let mut bias_init = rng.fill_i16_16();
            for v in &mut bias_init {
                *v = (*v).clamp(-2048, 2048);
            }
            let mut probs = [0u16; 16];
            if iter % 2 == 0 {
                let logits = rng.fill_i16_16();
                let mut cum = [0u16; 17];
                softmax_quantize_i16(&logits, &mut probs, &mut cum);
            } else {
                for p in &mut probs {
                    *p = 1 + (rng.next_u64() as u16 % 4096);
                }
            }
            let sym = (rng.next_u64() as usize) & 15;
            let lr_bias_q8 = if iter % 3 == 0 {
                rng.next_i16()
            } else {
                (rng.next_u64() as i16) & 15
            };

            let mut b_scalar = bias_init;
            let mut b_simd = bias_init;
            scalar::update_bias_row_int(&mut b_scalar, &probs, sym, lr_bias_q8);
            update_bias_row_int(&mut b_simd, &probs, sym, lr_bias_q8);
            assert_eq!(b_simd, b_scalar);
            for &v in &b_simd {
                assert!((-2048..=2048).contains(&v));
            }
        }
    }

    #[test]
    fn parity_dot_grad_i8_int() {
        let mut rng = XorShift64(0x8EBC_6AF0_9C88_C6E3);
        for iter in 0..10_000 {
            let row = rng.fill_i8_16();
            let mut probs = [0u16; 16];
            if iter % 2 == 0 {
                let logits = rng.fill_i16_16();
                let mut cum = [0u16; 17];
                softmax_quantize_i16(&logits, &mut probs, &mut cum);
            } else {
                for p in &mut probs {
                    *p = 1 + (rng.next_u64() as u16 % 4096);
                }
            }
            let sym = (rng.next_u64() as usize) & 15;

            let d_scalar = scalar::dot_grad_i8_int(&probs, sym, &row);
            let d_simd = dot_grad_i8_int(&probs, sym, &row);
            assert_eq!(d_simd.to_bits(), d_scalar.to_bits());
        }
    }
}
