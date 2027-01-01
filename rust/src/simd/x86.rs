//! x86_64 AVX2 / SSE4.1 (`std::arch::x86_64`) kernels with runtime feature dispatch.
//!
//! Every floating-point operation matches `scalar.rs` and `neon.rs` bit-for-bit
//! (no FMA, identical tree-reduction order, identical ties-to-even rounding).

#![cfg(target_arch = "x86_64")]
#![allow(dead_code)]

use std::arch::x86_64::*;

use crate::engine::TFREQ;
use crate::model::Model;
use crate::simd::scalar::{
    self, EXP_A, EXP_B, EXP_LUT_Q12, GRAD_DOT_INV_SCALE, MIX_INV_SCALE, ONE_HOT_4096, Q_INV_SCALE,
};

/* ============================== AVX2 Kernels ============================== */

#[target_feature(enable = "avx2")]
unsafe fn avx2_exp_ps(x: __m256) -> __m256 {
    let xc = _mm256_max_ps(x, _mm256_set1_ps(-10.0));
    let scaled = _mm256_mul_ps(xc, _mm256_set1_ps(EXP_A));
    let i = _mm256_add_epi32(_mm256_cvttps_epi32(scaled), _mm256_set1_epi32(EXP_B));
    _mm256_castsi256_ps(i)
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_silu_ps(x: __m256) -> __m256 {
    let neg_x = _mm256_sub_ps(_mm256_setzero_ps(), x);
    let nx = _mm256_max_ps(_mm256_min_ps(neg_x, _mm256_set1_ps(10.0)), _mm256_set1_ps(-10.0));
    let scaled = _mm256_mul_ps(nx, _mm256_set1_ps(EXP_A));
    let i = _mm256_add_epi32(_mm256_cvttps_epi32(scaled), _mm256_set1_epi32(EXP_B));
    let ex = _mm256_castsi256_ps(i);
    let den = _mm256_add_ps(_mm256_set1_ps(1.0), ex);
    _mm256_div_ps(x, den)
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_sum16_tree(lo: __m256, hi: __m256) -> f32 {
    let v = _mm256_add_ps(lo, hi);
    let v0 = _mm256_castps256_ps128(v);
    let v1 = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(v0, v1);
    let mut tmp = [0.0f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), s);
    (tmp[0] + tmp[2]) + (tmp[1] + tmp[3])
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_mix_fw_5_i8_to_f32(
    rows: [&[i8; 16]; 5],
    gw: [i8; 5],
    bias: &[f32; 16],
) -> [f32; 16] {
    let r0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[0].as_ptr() as *const __m128i));
    let r1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[1].as_ptr() as *const __m128i));
    let r2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[2].as_ptr() as *const __m128i));
    let r3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[3].as_ptr() as *const __m128i));
    let r4 = _mm256_cvtepi8_epi16(_mm_loadu_si128(rows[4].as_ptr() as *const __m128i));

    let mut acc = _mm256_mullo_epi16(r0, _mm256_set1_epi16(gw[0] as i16));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(r1, _mm256_set1_epi16(gw[1] as i16)));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(r2, _mm256_set1_epi16(gw[2] as i16)));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(r3, _mm256_set1_epi16(gw[3] as i16)));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(r4, _mm256_set1_epi16(gw[4] as i16)));

    let lo16 = _mm256_castsi256_si128(acc);
    let hi16 = _mm256_extracti128_si256::<1>(acc);
    let vscale = _mm256_set1_ps(MIX_INV_SCALE);

    let flo = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(lo16)), vscale);
    let fhi = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(hi16)), vscale);

    let mut out = [0.0f32; 16];
    let bp = bias.as_ptr();
    let op = out.as_mut_ptr();
    _mm256_storeu_ps(op, _mm256_add_ps(_mm256_loadu_ps(bp), flo));
    _mm256_storeu_ps(op.add(8), _mm256_add_ps(_mm256_loadu_ps(bp.add(8)), fhi));
    out
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_add_scaled_16(dst: &mut [f32; 16], src: &[f32; 16], w: f32) {
    let vw = _mm256_set1_ps(w);
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let d0 = _mm256_add_ps(_mm256_loadu_ps(dp), _mm256_mul_ps(_mm256_loadu_ps(sp), vw));
    let d1 = _mm256_add_ps(
        _mm256_loadu_ps(dp.add(8)),
        _mm256_mul_ps(_mm256_loadu_ps(sp.add(8)), vw),
    );
    _mm256_storeu_ps(dp, d0);
    _mm256_storeu_ps(dp.add(8), d1);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_matvec_32x16(
    h: &[f32; 32],
    wt: &[f32; 32 * 16],
    b: &[f32; 16],
    out: &mut [f32; 16],
) {
    let bp = b.as_ptr();
    let mut l0 = _mm256_loadu_ps(bp);
    let mut l1 = _mm256_loadu_ps(bp.add(8));
    let wp = wt.as_ptr();
    for j in 0..32 {
        let hj = _mm256_set1_ps(*h.get_unchecked(j));
        let w = wp.add(j * 16);
        l0 = _mm256_add_ps(l0, _mm256_mul_ps(_mm256_loadu_ps(w), hj));
        l1 = _mm256_add_ps(l1, _mm256_mul_ps(_mm256_loadu_ps(w.add(8)), hj));
    }
    let op = out.as_mut_ptr();
    _mm256_storeu_ps(op, l0);
    _mm256_storeu_ps(op.add(8), l1);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_backbone_forward_hi(
    m: &Model,
    p1: usize,
    p2: usize,
    p3: usize,
    p4: usize,
    h_out: &mut [f32; 32],
    lg_hi: &mut [f32; 16],
) {
    let delta = p1.wrapping_sub(p2) & 255;
    let a = m.fe1.0.as_ptr().add(p1 * 32);
    let b = m.fe2.0.as_ptr().add(p2 * 32);
    let c = m.fe3.0.as_ptr().add(p3 * 32);
    let d = m.fe4.0.as_ptr().add(p4 * 32);
    let e = m.fed.0.as_ptr().add(delta * 32);
    let hp = h_out.as_mut_ptr();
    for k in 0..4 {
        let off = k * 8;
        let s = _mm256_add_ps(
            _mm256_add_ps(_mm256_loadu_ps(a.add(off)), _mm256_loadu_ps(b.add(off))),
            _mm256_add_ps(
                _mm256_loadu_ps(c.add(off)),
                _mm256_add_ps(_mm256_loadu_ps(d.add(off)), _mm256_loadu_ps(e.add(off))),
            ),
        );
        _mm256_storeu_ps(hp.add(off), avx2_silu_ps(s));
    }
    avx2_matvec_32x16(h_out, &m.hi_wt.0, &m.hi_b.0, lg_hi);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_backbone_forward_lo(
    m: &Model,
    h_in: &[f32; 32],
    hi: usize,
    lg_lo: &mut [f32; 16],
) {
    let he = m.hi_emb.0.as_ptr().add(hi * 32);
    let hp = h_in.as_ptr();
    let mut g = [0.0f32; 32];
    let gp = g.as_mut_ptr();
    for k in 0..4 {
        let off = k * 8;
        let s = _mm256_add_ps(_mm256_loadu_ps(hp.add(off)), _mm256_loadu_ps(he.add(off)));
        _mm256_storeu_ps(gp.add(off), avx2_silu_ps(s));
    }
    avx2_matvec_32x16(&g, &m.lo_wt.0, &m.lo_b.0, lg_lo);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_softmax_quantize(
    logits: &[f32; 16],
    probs: &mut [f32; 16],
    cum: &mut [u16; 17],
) {
    let lp = logits.as_ptr();
    let l0 = _mm256_loadu_ps(lp);
    let l1 = _mm256_loadu_ps(lp.add(8));

    let m8 = _mm256_max_ps(l0, l1);
    let m4 = _mm_max_ps(_mm256_castps256_ps128(m8), _mm256_extractf128_ps::<1>(m8));
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps::<1>(m2, m2));
    let mx = _mm_cvtss_f32(m1);
    let vmx = _mm256_set1_ps(mx);

    let e0 = avx2_exp_ps(_mm256_sub_ps(l0, vmx));
    let e1 = avx2_exp_ps(_mm256_sub_ps(l1, vmx));

    let sum = avx2_sum16_tree(e0, e1);
    let inv = 1.0f32 / sum;
    let vinv = _mm256_set1_ps(inv);

    let pp = probs.as_mut_ptr();
    _mm256_storeu_ps(pp, _mm256_mul_ps(e0, vinv));
    _mm256_storeu_ps(pp.add(8), _mm256_mul_ps(e1, vinv));

    let scale = inv * ((TFREQ - 32) as f32);
    let vscale = _mm256_set1_ps(scale);
    let q0 = _mm256_cvttps_epi32(_mm256_mul_ps(e0, vscale));
    let q1 = _mm256_cvttps_epi32(_mm256_mul_ps(e1, vscale));

    // Pack 16x i32 -> 16x i16 in order, add 1, and compute SIMD parallel prefix sum (no stack spill).
    let q16 = _mm256_add_epi16(
        _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(q0, q1)),
        _mm256_set1_epi16(1),
    );
    let mut lo = _mm256_castsi256_si128(q16);
    let mut hi = _mm256_extracti128_si256::<1>(q16);

    lo = _mm_add_epi16(lo, _mm_slli_si128::<2>(lo));
    lo = _mm_add_epi16(lo, _mm_slli_si128::<4>(lo));
    lo = _mm_add_epi16(lo, _mm_slli_si128::<8>(lo));

    hi = _mm_add_epi16(hi, _mm_slli_si128::<2>(hi));
    hi = _mm_add_epi16(hi, _mm_slli_si128::<4>(hi));
    hi = _mm_add_epi16(hi, _mm_slli_si128::<8>(hi));
    let carry = _mm_set1_epi16(_mm_extract_epi16::<7>(lo) as i16);
    hi = _mm_add_epi16(hi, carry);
    hi = _mm_insert_epi16::<7>(hi, TFREQ as i32);

    cum[0] = 0;
    _mm_storeu_si128(cum.as_mut_ptr().add(1) as *mut __m128i, lo);
    _mm_storeu_si128(cum.as_mut_ptr().add(9) as *mut __m128i, hi);
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
    // All cum values are in 0..=4096 (< 32768), so signed i16 comparison (v + 1) > cum[i]
    // is exact for v >= cum[i].
    let q = _mm256_loadu_si256(cum.as_ptr().add(1) as *const __m256i);
    let vp1 = _mm256_set1_epi16((v + 1) as i16);
    let cmp = _mm256_cmpgt_epi16(vp1, q);
    let mask = _mm256_movemask_epi8(cmp) as u32;
    (mask.count_ones() >> 1) as usize
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_f32_16(g: &[f32; 16], l: &[f32; 16]) -> f32 {
    let gp = g.as_ptr();
    let lp = l.as_ptr();
    let p0 = _mm256_mul_ps(_mm256_loadu_ps(gp), _mm256_loadu_ps(lp));
    let p1 = _mm256_mul_ps(_mm256_loadu_ps(gp.add(8)), _mm256_loadu_ps(lp.add(8)));
    avx2_sum16_tree(p0, p1)
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_f32_i8_16(g: &[f32; 16], v: &[i8; 16]) -> f32 {
    let v16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(v.as_ptr() as *const __m128i));
    let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v16)));
    let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v16)));
    let gp = g.as_ptr();
    let p0 = _mm256_mul_ps(_mm256_loadu_ps(gp), f0);
    let p1 = _mm256_mul_ps(_mm256_loadu_ps(gp.add(8)), f1);
    avx2_sum16_tree(p0, p1) * Q_INV_SCALE
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_update_i8_row(row: &mut [i8; 16], g: &[f32; 16], lr_q: f32, decay: f32) {
    let v16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.as_ptr() as *const __m128i));
    let r0 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(v16)));
    let r1 = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v16)));

    let vdec = _mm256_set1_ps(decay);
    let vlr = _mm256_set1_ps(lr_q);
    let gp = g.as_ptr();

    let n0 = _mm256_sub_ps(
        _mm256_mul_ps(r0, vdec),
        _mm256_mul_ps(_mm256_loadu_ps(gp), vlr),
    );
    let n1 = _mm256_sub_ps(
        _mm256_mul_ps(r1, vdec),
        _mm256_mul_ps(_mm256_loadu_ps(gp.add(8)), vlr),
    );

    let i0 = _mm256_cvtps_epi32(n0);
    let i1 = _mm256_cvtps_epi32(n1);

    let p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256::<1>(i0));
    let p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256::<1>(i1));
    let packed = _mm_packs_epi16(p0, p1);
    _mm_storeu_si128(row.as_mut_ptr() as *mut __m128i, packed);
}

#[target_feature(enable = "avx2")]
unsafe fn avx2_update_bias_row(row: &mut [f32; 16], g: &[f32; 16], lr: f32, decay: f32) {
    let vdec = _mm256_set1_ps(decay);
    let vlr = _mm256_set1_ps(lr);
    let rp = row.as_mut_ptr();
    let gp = g.as_ptr();
    let n0 = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_loadu_ps(rp), vdec),
        _mm256_mul_ps(_mm256_loadu_ps(gp), vlr),
    );
    let n1 = _mm256_sub_ps(
        _mm256_mul_ps(_mm256_loadu_ps(rp.add(8)), vdec),
        _mm256_mul_ps(_mm256_loadu_ps(gp.add(8)), vlr),
    );
    _mm256_storeu_ps(rp, n0);
    _mm256_storeu_ps(rp.add(8), n1);
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_mix_fw_3_i8_to_i16(
    r0: &[i8; 16],
    r1: &[i8; 16],
    r2: &[i8; 16],
    gw: &[i8; 3],
    bias_q8: &[i16; 16],
    out_q8: &mut [i16; 16],
) {
    let v0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(r0.as_ptr() as *const __m128i));
    let v1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(r1.as_ptr() as *const __m128i));
    let v2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(r2.as_ptr() as *const __m128i));

    let mut acc = _mm256_mullo_epi16(v0, _mm256_set1_epi16(gw[0] as i16));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(v1, _mm256_set1_epi16(gw[1] as i16)));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(v2, _mm256_set1_epi16(gw[2] as i16)));

    let b = _mm256_loadu_si256(bias_q8.as_ptr() as *const __m256i);
    let out = _mm256_adds_epi16(b, _mm256_srai_epi16::<1>(acc));
    _mm256_storeu_si256(out_q8.as_mut_ptr() as *mut __m256i, out);
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_mix_fw_5_i8_to_i16(
    r0: &[i8; 16],
    r1: &[i8; 16],
    r2: &[i8; 16],
    r3: &[i8; 16],
    r4: &[i8; 16],
    gw: &[i8; 5],
    bias_q8: &[i16; 16],
    out_q8: &mut [i16; 16],
) {
    let v0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(r0.as_ptr() as *const __m128i));
    let v1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(r1.as_ptr() as *const __m128i));
    let v2 = _mm256_cvtepi8_epi16(_mm_loadu_si128(r2.as_ptr() as *const __m128i));
    let v3 = _mm256_cvtepi8_epi16(_mm_loadu_si128(r3.as_ptr() as *const __m128i));
    let v4 = _mm256_cvtepi8_epi16(_mm_loadu_si128(r4.as_ptr() as *const __m128i));

    let mut acc = _mm256_mullo_epi16(v0, _mm256_set1_epi16(gw[0] as i16));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(v1, _mm256_set1_epi16(gw[1] as i16)));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(v2, _mm256_set1_epi16(gw[2] as i16)));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(v3, _mm256_set1_epi16(gw[3] as i16)));
    acc = _mm256_add_epi16(acc, _mm256_mullo_epi16(v4, _mm256_set1_epi16(gw[4] as i16)));

    let b = _mm256_loadu_si256(bias_q8.as_ptr() as *const __m256i);
    let out = _mm256_adds_epi16(b, _mm256_srai_epi16::<1>(acc));
    _mm256_storeu_si256(out_q8.as_mut_ptr() as *mut __m256i, out);
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_softmax_quantize_i16(
    logits_q8: &[i16; 16],
    probs_q12: &mut [u16; 16],
    cum: &mut [u16; 17],
) {
    let v = _mm256_loadu_si256(logits_q8.as_ptr() as *const __m256i);
    let m8 = _mm_max_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let m4 = _mm_max_epi16(m8, _mm_srli_si128::<8>(m8));
    let m2 = _mm_max_epi16(m4, _mm_srli_si128::<4>(m4));
    let m1 = _mm_max_epi16(m2, _mm_srli_si128::<2>(m2));
    let mx = _mm_extract_epi16::<0>(m1) as i16;

    let diff = _mm256_min_epi16(
        _mm256_subs_epi16(_mm256_set1_epi16(mx), v),
        _mm256_set1_epi16(2047),
    );
    let idx = _mm256_srli_epi16::<3>(diff);
    // Pack 16x u16 indices in [0, 255] -> 16x u8 -> 2 GPRs (zero stack spill).
    let idx_u8 = _mm_packus_epi16(
        _mm256_castsi256_si128(idx),
        _mm256_extracti128_si256::<1>(idx),
    );
    let idx_lo = _mm_cvtsi128_si64(idx_u8) as u64;
    let idx_hi = _mm_extract_epi64::<1>(idx_u8) as u64;

    let lut = EXP_LUT_Q12.as_ptr();
    let e0_0 = *lut.add((idx_lo & 0xFF) as usize) as u64;
    let e0_1 = *lut.add(((idx_lo >> 8) & 0xFF) as usize) as u64;
    let e0_2 = *lut.add(((idx_lo >> 16) & 0xFF) as usize) as u64;
    let e0_3 = *lut.add(((idx_lo >> 24) & 0xFF) as usize) as u64;
    let e0_4 = *lut.add(((idx_lo >> 32) & 0xFF) as usize) as u64;
    let e0_5 = *lut.add(((idx_lo >> 40) & 0xFF) as usize) as u64;
    let e0_6 = *lut.add(((idx_lo >> 48) & 0xFF) as usize) as u64;
    let e0_7 = *lut.add((idx_lo >> 56) as usize) as u64;

    let e1_0 = *lut.add((idx_hi & 0xFF) as usize) as u64;
    let e1_1 = *lut.add(((idx_hi >> 8) & 0xFF) as usize) as u64;
    let e1_2 = *lut.add(((idx_hi >> 16) & 0xFF) as usize) as u64;
    let e1_3 = *lut.add(((idx_hi >> 24) & 0xFF) as usize) as u64;
    let e1_4 = *lut.add(((idx_hi >> 32) & 0xFF) as usize) as u64;
    let e1_5 = *lut.add(((idx_hi >> 40) & 0xFF) as usize) as u64;
    let e1_6 = *lut.add(((idx_hi >> 48) & 0xFF) as usize) as u64;
    let e1_7 = *lut.add((idx_hi >> 56) as usize) as u64;

    let sum = ((e0_0 + e0_1 + e0_2 + e0_3)
        + (e0_4 + e0_5 + e0_6 + e0_7)
        + (e1_0 + e1_1 + e1_2 + e1_3)
        + (e1_4 + e1_5 + e1_6 + e1_7)) as u32;

    let w0 = (e0_0 | (e0_1 << 16) | (e0_2 << 32) | (e0_3 << 48)) as i64;
    let w1 = (e0_4 | (e0_5 << 16) | (e0_6 << 32) | (e0_7 << 48)) as i64;
    let w2 = (e1_0 | (e1_1 << 16) | (e1_2 << 32) | (e1_3 << 48)) as i64;
    let w3 = (e1_4 | (e1_5 << 16) | (e1_6 << 32) | (e1_7 << 48)) as i64;

    let recip_p = ((4096u32 << 16) / sum) as u16;
    let recip_q = (((TFREQ - 32) << 16) / sum) as u16;
    let ev = _mm256_set_epi64x(w3, w2, w1, w0);
    let one = _mm256_set1_epi16(1);

    let p = _mm256_max_epu16(
        _mm256_mulhi_epu16(ev, _mm256_set1_epi16(recip_p as i16)),
        one,
    );
    _mm256_storeu_si256(probs_q12.as_mut_ptr() as *mut __m256i, p);

    let q = _mm256_add_epi16(
        one,
        _mm256_mulhi_epu16(ev, _mm256_set1_epi16(recip_q as i16)),
    );
    let mut q0 = _mm256_castsi256_si128(q);
    let mut q1 = _mm256_extracti128_si256::<1>(q);

    q0 = _mm_add_epi16(q0, _mm_slli_si128::<2>(q0));
    q0 = _mm_add_epi16(q0, _mm_slli_si128::<4>(q0));
    q0 = _mm_add_epi16(q0, _mm_slli_si128::<8>(q0));

    q1 = _mm_add_epi16(q1, _mm_slli_si128::<2>(q1));
    q1 = _mm_add_epi16(q1, _mm_slli_si128::<4>(q1));
    q1 = _mm_add_epi16(q1, _mm_slli_si128::<8>(q1));
    let carry = _mm_set1_epi16(_mm_extract_epi16::<7>(q0) as i16);
    q1 = _mm_add_epi16(q1, carry);
    q1 = _mm_insert_epi16::<7>(q1, TFREQ as i32);

    cum[0] = 0;
    _mm_storeu_si128(cum.as_mut_ptr().add(1) as *mut __m128i, q0);
    _mm_storeu_si128(cum.as_mut_ptr().add(9) as *mut __m128i, q1);
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_update_i8_row_int(
    row: &mut [i8; 16],
    probs_q12: &[u16; 16],
    sym: usize,
    lr_q4: i16,
) {
    let oh = &ONE_HOT_4096[sym & 15];
    let p = _mm256_loadu_si256(probs_q12.as_ptr() as *const __m256i);
    let g = _mm256_sub_epi16(p, _mm256_loadu_si256(oh.as_ptr() as *const __m256i));

    let vlr = _mm256_set1_epi32(lr_q4 as i32);
    let vhalf = _mm256_set1_epi32(2048);
    let g_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(g));
    let g_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(g));
    let s_lo = _mm256_srai_epi32::<12>(_mm256_add_epi32(_mm256_mullo_epi32(g_lo, vlr), vhalf));
    let s_hi = _mm256_srai_epi32::<12>(_mm256_add_epi32(_mm256_mullo_epi32(g_hi, vlr), vhalf));

    let step = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(s_lo, s_hi));
    let r = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.as_ptr() as *const __m128i));
    let n = _mm256_subs_epi16(r, step);
    let packed = _mm_max_epi8(
        _mm_packs_epi16(
            _mm256_castsi256_si128(n),
            _mm256_extracti128_si256::<1>(n),
        ),
        _mm_set1_epi8(-127),
    );
    _mm_storeu_si128(row.as_mut_ptr() as *mut __m128i, packed);
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_update_bias_row_int(
    bias_q8: &mut [i16; 16],
    probs_q12: &[u16; 16],
    sym: usize,
    lr_bias_q8: i16,
) {
    let oh = &ONE_HOT_4096[sym & 15];
    let p = _mm256_loadu_si256(probs_q12.as_ptr() as *const __m256i);
    let g = _mm256_sub_epi16(p, _mm256_loadu_si256(oh.as_ptr() as *const __m256i));

    let vlr = _mm256_set1_epi32(lr_bias_q8 as i32);
    let vhalf = _mm256_set1_epi32(2048);
    let g_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(g));
    let g_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(g));
    let s_lo = _mm256_srai_epi32::<12>(_mm256_add_epi32(_mm256_mullo_epi32(g_lo, vlr), vhalf));
    let s_hi = _mm256_srai_epi32::<12>(_mm256_add_epi32(_mm256_mullo_epi32(g_hi, vlr), vhalf));
    let step = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(s_lo, s_hi));

    let b = _mm256_loadu_si256(bias_q8.as_ptr() as *const __m256i);
    let d = _mm256_sub_epi16(
        b,
        _mm256_srai_epi16::<8>(_mm256_add_epi16(b, _mm256_set1_epi16(128))),
    );
    let n = _mm256_min_epi16(
        _mm256_max_epi16(_mm256_subs_epi16(d, step), _mm256_set1_epi16(-2048)),
        _mm256_set1_epi16(2048),
    );
    _mm256_storeu_si256(bias_q8.as_mut_ptr() as *mut __m256i, n);
}

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_grad_i8_int(probs_q12: &[u16; 16], sym: usize, row: &[i8; 16]) -> f32 {
    let oh = &ONE_HOT_4096[sym & 15];
    let p = _mm256_loadu_si256(probs_q12.as_ptr() as *const __m256i);
    let g = _mm256_sub_epi16(p, _mm256_loadu_si256(oh.as_ptr() as *const __m256i));
    let r = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.as_ptr() as *const __m128i));

    let prod32 = _mm256_madd_epi16(g, r);
    let s4 = _mm_add_epi32(
        _mm256_castsi256_si128(prod32),
        _mm256_extracti128_si256::<1>(prod32),
    );
    let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    let total = _mm_cvtsi128_si32(s1);
    (total as f32) * GRAD_DOT_INV_SCALE
}

/* ============================== SSE4.1 Kernels ============================== */

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_sum4_tree(e0: __m128, e1: __m128, e2: __m128, e3: __m128) -> f32 {
    let s = _mm_add_ps(_mm_add_ps(e0, e2), _mm_add_ps(e1, e3));
    let mut tmp = [0.0f32; 4];
    _mm_storeu_ps(tmp.as_mut_ptr(), s);
    (tmp[0] + tmp[2]) + (tmp[1] + tmp[3])
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_mix_fw_5_i8_to_f32(
    rows: [&[i8; 16]; 5],
    gw: [i8; 5],
    bias: &[f32; 16],
) -> [f32; 16] {
    let mut acc_lo = _mm_setzero_si128();
    let mut acc_hi = _mm_setzero_si128();
    for k in 0..5 {
        let raw = _mm_loadu_si128(rows[k].as_ptr() as *const __m128i);
        let lo = _mm_cvtepi8_epi16(raw);
        let hi = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(raw));
        let vg = _mm_set1_epi16(gw[k] as i16);
        acc_lo = _mm_add_epi16(acc_lo, _mm_mullo_epi16(lo, vg));
        acc_hi = _mm_add_epi16(acc_hi, _mm_mullo_epi16(hi, vg));
    }

    let vscale = _mm_set1_ps(MIX_INV_SCALE);
    let f0 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(acc_lo)), vscale);
    let f1 = _mm_mul_ps(
        _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(acc_lo))),
        vscale,
    );
    let f2 = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi16_epi32(acc_hi)), vscale);
    let f3 = _mm_mul_ps(
        _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(acc_hi))),
        vscale,
    );

    let mut out = [0.0f32; 16];
    let bp = bias.as_ptr();
    let op = out.as_mut_ptr();
    _mm_storeu_ps(op, _mm_add_ps(_mm_loadu_ps(bp), f0));
    _mm_storeu_ps(op.add(4), _mm_add_ps(_mm_loadu_ps(bp.add(4)), f1));
    _mm_storeu_ps(op.add(8), _mm_add_ps(_mm_loadu_ps(bp.add(8)), f2));
    _mm_storeu_ps(op.add(12), _mm_add_ps(_mm_loadu_ps(bp.add(12)), f3));
    out
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
    let q0 = _mm_loadu_si128(cum.as_ptr().add(1) as *const __m128i);
    let q1 = _mm_loadu_si128(cum.as_ptr().add(9) as *const __m128i);
    let vp1 = _mm_set1_epi16((v + 1) as i16);
    let m0 = _mm_movemask_epi8(_mm_cmpgt_epi16(vp1, q0)) as u32;
    let m1 = _mm_movemask_epi8(_mm_cmpgt_epi16(vp1, q1)) as u32;
    ((m0.count_ones() + m1.count_ones()) >> 1) as usize
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_dot_f32_16(g: &[f32; 16], l: &[f32; 16]) -> f32 {
    let gp = g.as_ptr();
    let lp = l.as_ptr();
    let p0 = _mm_mul_ps(_mm_loadu_ps(gp), _mm_loadu_ps(lp));
    let p1 = _mm_mul_ps(_mm_loadu_ps(gp.add(4)), _mm_loadu_ps(lp.add(4)));
    let p2 = _mm_mul_ps(_mm_loadu_ps(gp.add(8)), _mm_loadu_ps(lp.add(8)));
    let p3 = _mm_mul_ps(_mm_loadu_ps(gp.add(12)), _mm_loadu_ps(lp.add(12)));
    sse41_sum4_tree(p0, p1, p2, p3)
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_update_i8_row(row: &mut [i8; 16], g: &[f32; 16], lr_q: f32, decay: f32) {
    let raw = _mm_loadu_si128(row.as_ptr() as *const __m128i);
    let lo16 = _mm_cvtepi8_epi16(raw);
    let hi16 = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(raw));

    let r0 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(lo16));
    let r1 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(lo16)));
    let r2 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(hi16));
    let r3 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(hi16)));

    let vdec = _mm_set1_ps(decay);
    let vlr = _mm_set1_ps(lr_q);
    let gp = g.as_ptr();

    let n0 = _mm_sub_ps(_mm_mul_ps(r0, vdec), _mm_mul_ps(_mm_loadu_ps(gp), vlr));
    let n1 = _mm_sub_ps(
        _mm_mul_ps(r1, vdec),
        _mm_mul_ps(_mm_loadu_ps(gp.add(4)), vlr),
    );
    let n2 = _mm_sub_ps(
        _mm_mul_ps(r2, vdec),
        _mm_mul_ps(_mm_loadu_ps(gp.add(8)), vlr),
    );
    let n3 = _mm_sub_ps(
        _mm_mul_ps(r3, vdec),
        _mm_mul_ps(_mm_loadu_ps(gp.add(12)), vlr),
    );

    let p0 = _mm_packs_epi32(_mm_cvtps_epi32(n0), _mm_cvtps_epi32(n1));
    let p1 = _mm_packs_epi32(_mm_cvtps_epi32(n2), _mm_cvtps_epi32(n3));
    _mm_storeu_si128(row.as_mut_ptr() as *mut __m128i, _mm_packs_epi16(p0, p1));
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_mix_fw_3_i8_to_i16(
    r0: &[i8; 16],
    r1: &[i8; 16],
    r2: &[i8; 16],
    gw: &[i8; 3],
    bias_q8: &[i16; 16],
    out_q8: &mut [i16; 16],
) {
    let rows = [r0, r1, r2];
    let mut acc_lo = _mm_setzero_si128();
    let mut acc_hi = _mm_setzero_si128();
    for k in 0..3 {
        let raw = _mm_loadu_si128(rows[k].as_ptr() as *const __m128i);
        let lo = _mm_cvtepi8_epi16(raw);
        let hi = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(raw));
        let vg = _mm_set1_epi16(gw[k] as i16);
        acc_lo = _mm_add_epi16(acc_lo, _mm_mullo_epi16(lo, vg));
        acc_hi = _mm_add_epi16(acc_hi, _mm_mullo_epi16(hi, vg));
    }
    let b0 = _mm_loadu_si128(bias_q8.as_ptr() as *const __m128i);
    let b1 = _mm_loadu_si128(bias_q8.as_ptr().add(8) as *const __m128i);
    _mm_storeu_si128(
        out_q8.as_mut_ptr() as *mut __m128i,
        _mm_adds_epi16(b0, _mm_srai_epi16::<1>(acc_lo)),
    );
    _mm_storeu_si128(
        out_q8.as_mut_ptr().add(8) as *mut __m128i,
        _mm_adds_epi16(b1, _mm_srai_epi16::<1>(acc_hi)),
    );
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_mix_fw_5_i8_to_i16(
    r0: &[i8; 16],
    r1: &[i8; 16],
    r2: &[i8; 16],
    r3: &[i8; 16],
    r4: &[i8; 16],
    gw: &[i8; 5],
    bias_q8: &[i16; 16],
    out_q8: &mut [i16; 16],
) {
    let rows = [r0, r1, r2, r3, r4];
    let mut acc_lo = _mm_setzero_si128();
    let mut acc_hi = _mm_setzero_si128();
    for k in 0..5 {
        let raw = _mm_loadu_si128(rows[k].as_ptr() as *const __m128i);
        let lo = _mm_cvtepi8_epi16(raw);
        let hi = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(raw));
        let vg = _mm_set1_epi16(gw[k] as i16);
        acc_lo = _mm_add_epi16(acc_lo, _mm_mullo_epi16(lo, vg));
        acc_hi = _mm_add_epi16(acc_hi, _mm_mullo_epi16(hi, vg));
    }
    let b0 = _mm_loadu_si128(bias_q8.as_ptr() as *const __m128i);
    let b1 = _mm_loadu_si128(bias_q8.as_ptr().add(8) as *const __m128i);
    _mm_storeu_si128(
        out_q8.as_mut_ptr() as *mut __m128i,
        _mm_adds_epi16(b0, _mm_srai_epi16::<1>(acc_lo)),
    );
    _mm_storeu_si128(
        out_q8.as_mut_ptr().add(8) as *mut __m128i,
        _mm_adds_epi16(b1, _mm_srai_epi16::<1>(acc_hi)),
    );
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_softmax_quantize_i16(
    logits_q8: &[i16; 16],
    probs_q12: &mut [u16; 16],
    cum: &mut [u16; 17],
) {
    let l0 = _mm_loadu_si128(logits_q8.as_ptr() as *const __m128i);
    let l1 = _mm_loadu_si128(logits_q8.as_ptr().add(8) as *const __m128i);
    let m8 = _mm_max_epi16(l0, l1);
    let m4 = _mm_max_epi16(m8, _mm_srli_si128::<8>(m8));
    let m2 = _mm_max_epi16(m4, _mm_srli_si128::<4>(m4));
    let m1 = _mm_max_epi16(m2, _mm_srli_si128::<2>(m2));
    let mx = _mm_extract_epi16::<0>(m1) as i16;

    let vmx = _mm_set1_epi16(mx);
    let vmax = _mm_set1_epi16(2047);
    let idx0 = _mm_srli_epi16::<3>(_mm_min_epi16(_mm_subs_epi16(vmx, l0), vmax));
    let idx1 = _mm_srli_epi16::<3>(_mm_min_epi16(_mm_subs_epi16(vmx, l1), vmax));

    // Pack 16x u16 indices in [0, 255] -> 16x u8 -> 2 GPRs (zero stack spill).
    let idx_u8 = _mm_packus_epi16(idx0, idx1);
    let idx_lo = _mm_cvtsi128_si64(idx_u8) as u64;
    let idx_hi = _mm_extract_epi64::<1>(idx_u8) as u64;

    let lut = EXP_LUT_Q12.as_ptr();
    let e0_0 = *lut.add((idx_lo & 0xFF) as usize) as u64;
    let e0_1 = *lut.add(((idx_lo >> 8) & 0xFF) as usize) as u64;
    let e0_2 = *lut.add(((idx_lo >> 16) & 0xFF) as usize) as u64;
    let e0_3 = *lut.add(((idx_lo >> 24) & 0xFF) as usize) as u64;
    let e0_4 = *lut.add(((idx_lo >> 32) & 0xFF) as usize) as u64;
    let e0_5 = *lut.add(((idx_lo >> 40) & 0xFF) as usize) as u64;
    let e0_6 = *lut.add(((idx_lo >> 48) & 0xFF) as usize) as u64;
    let e0_7 = *lut.add((idx_lo >> 56) as usize) as u64;

    let e1_0 = *lut.add((idx_hi & 0xFF) as usize) as u64;
    let e1_1 = *lut.add(((idx_hi >> 8) & 0xFF) as usize) as u64;
    let e1_2 = *lut.add(((idx_hi >> 16) & 0xFF) as usize) as u64;
    let e1_3 = *lut.add(((idx_hi >> 24) & 0xFF) as usize) as u64;
    let e1_4 = *lut.add(((idx_hi >> 32) & 0xFF) as usize) as u64;
    let e1_5 = *lut.add(((idx_hi >> 40) & 0xFF) as usize) as u64;
    let e1_6 = *lut.add(((idx_hi >> 48) & 0xFF) as usize) as u64;
    let e1_7 = *lut.add((idx_hi >> 56) as usize) as u64;

    let sum = ((e0_0 + e0_1 + e0_2 + e0_3)
        + (e0_4 + e0_5 + e0_6 + e0_7)
        + (e1_0 + e1_1 + e1_2 + e1_3)
        + (e1_4 + e1_5 + e1_6 + e1_7)) as u32;

    let w0 = (e0_0 | (e0_1 << 16) | (e0_2 << 32) | (e0_3 << 48)) as i64;
    let w1 = (e0_4 | (e0_5 << 16) | (e0_6 << 32) | (e0_7 << 48)) as i64;
    let w2 = (e1_0 | (e1_1 << 16) | (e1_2 << 32) | (e1_3 << 48)) as i64;
    let w3 = (e1_4 | (e1_5 << 16) | (e1_6 << 32) | (e1_7 << 48)) as i64;

    let recip_p = ((4096u32 << 16) / sum) as u16;
    let recip_q = (((TFREQ - 32) << 16) / sum) as u16;
    let e0 = _mm_set_epi64x(w1, w0);
    let e1 = _mm_set_epi64x(w3, w2);
    let vrp = _mm_set1_epi16(recip_p as i16);
    let vrq = _mm_set1_epi16(recip_q as i16);
    let one = _mm_set1_epi16(1);

    _mm_storeu_si128(
        probs_q12.as_mut_ptr() as *mut __m128i,
        _mm_max_epu16(_mm_mulhi_epu16(e0, vrp), one),
    );
    _mm_storeu_si128(
        probs_q12.as_mut_ptr().add(8) as *mut __m128i,
        _mm_max_epu16(_mm_mulhi_epu16(e1, vrp), one),
    );

    let mut q0 = _mm_add_epi16(one, _mm_mulhi_epu16(e0, vrq));
    let mut q1 = _mm_add_epi16(one, _mm_mulhi_epu16(e1, vrq));

    q0 = _mm_add_epi16(q0, _mm_slli_si128::<2>(q0));
    q0 = _mm_add_epi16(q0, _mm_slli_si128::<4>(q0));
    q0 = _mm_add_epi16(q0, _mm_slli_si128::<8>(q0));

    q1 = _mm_add_epi16(q1, _mm_slli_si128::<2>(q1));
    q1 = _mm_add_epi16(q1, _mm_slli_si128::<4>(q1));
    q1 = _mm_add_epi16(q1, _mm_slli_si128::<8>(q1));
    let carry = _mm_set1_epi16(_mm_extract_epi16::<7>(q0) as i16);
    q1 = _mm_add_epi16(q1, carry);
    q1 = _mm_insert_epi16::<7>(q1, TFREQ as i32);

    cum[0] = 0;
    _mm_storeu_si128(cum.as_mut_ptr().add(1) as *mut __m128i, q0);
    _mm_storeu_si128(cum.as_mut_ptr().add(9) as *mut __m128i, q1);
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_update_i8_row_int(
    row: &mut [i8; 16],
    probs_q12: &[u16; 16],
    sym: usize,
    lr_q4: i16,
) {
    let oh = &ONE_HOT_4096[sym & 15];
    let g0 = _mm_sub_epi16(
        _mm_loadu_si128(probs_q12.as_ptr() as *const __m128i),
        _mm_loadu_si128(oh.as_ptr() as *const __m128i),
    );
    let g1 = _mm_sub_epi16(
        _mm_loadu_si128(probs_q12.as_ptr().add(8) as *const __m128i),
        _mm_loadu_si128(oh.as_ptr().add(8) as *const __m128i),
    );

    let vlr = _mm_set1_epi32(lr_q4 as i32);
    let vhalf = _mm_set1_epi32(2048);
    let s0 = _mm_srai_epi32::<12>(_mm_add_epi32(_mm_mullo_epi32(_mm_cvtepi16_epi32(g0), vlr), vhalf));
    let s1 = _mm_srai_epi32::<12>(_mm_add_epi32(_mm_mullo_epi32(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(g0)), vlr), vhalf));
    let s2 = _mm_srai_epi32::<12>(_mm_add_epi32(_mm_mullo_epi32(_mm_cvtepi16_epi32(g1), vlr), vhalf));
    let s3 = _mm_srai_epi32::<12>(_mm_add_epi32(_mm_mullo_epi32(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(g1)), vlr), vhalf));
    let step0 = _mm_packs_epi32(s0, s1);
    let step1 = _mm_packs_epi32(s2, s3);

    let raw = _mm_loadu_si128(row.as_ptr() as *const __m128i);
    let r0 = _mm_cvtepi8_epi16(raw);
    let r1 = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(raw));
    let n0 = _mm_subs_epi16(r0, step0);
    let n1 = _mm_subs_epi16(r1, step1);
    let packed = _mm_max_epi8(_mm_packs_epi16(n0, n1), _mm_set1_epi8(-127));
    _mm_storeu_si128(row.as_mut_ptr() as *mut __m128i, packed);
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_update_bias_row_int(
    bias_q8: &mut [i16; 16],
    probs_q12: &[u16; 16],
    sym: usize,
    lr_bias_q8: i16,
) {
    let oh = &ONE_HOT_4096[sym & 15];
    let g0 = _mm_sub_epi16(
        _mm_loadu_si128(probs_q12.as_ptr() as *const __m128i),
        _mm_loadu_si128(oh.as_ptr() as *const __m128i),
    );
    let g1 = _mm_sub_epi16(
        _mm_loadu_si128(probs_q12.as_ptr().add(8) as *const __m128i),
        _mm_loadu_si128(oh.as_ptr().add(8) as *const __m128i),
    );

    let vlr = _mm_set1_epi32(lr_bias_q8 as i32);
    let vhalf = _mm_set1_epi32(2048);
    let s0 = _mm_srai_epi32::<12>(_mm_add_epi32(_mm_mullo_epi32(_mm_cvtepi16_epi32(g0), vlr), vhalf));
    let s1 = _mm_srai_epi32::<12>(_mm_add_epi32(_mm_mullo_epi32(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(g0)), vlr), vhalf));
    let s2 = _mm_srai_epi32::<12>(_mm_add_epi32(_mm_mullo_epi32(_mm_cvtepi16_epi32(g1), vlr), vhalf));
    let s3 = _mm_srai_epi32::<12>(_mm_add_epi32(_mm_mullo_epi32(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(g1)), vlr), vhalf));
    let step0 = _mm_packs_epi32(s0, s1);
    let step1 = _mm_packs_epi32(s2, s3);

    let b0 = _mm_loadu_si128(bias_q8.as_ptr() as *const __m128i);
    let b1 = _mm_loadu_si128(bias_q8.as_ptr().add(8) as *const __m128i);
    let v128 = _mm_set1_epi16(128);
    let d0 = _mm_sub_epi16(b0, _mm_srai_epi16::<8>(_mm_add_epi16(b0, v128)));
    let d1 = _mm_sub_epi16(b1, _mm_srai_epi16::<8>(_mm_add_epi16(b1, v128)));
    let lo_b = _mm_set1_epi16(-2048);
    let hi_b = _mm_set1_epi16(2048);
    let n0 = _mm_min_epi16(_mm_max_epi16(_mm_subs_epi16(d0, step0), lo_b), hi_b);
    let n1 = _mm_min_epi16(_mm_max_epi16(_mm_subs_epi16(d1, step1), lo_b), hi_b);
    _mm_storeu_si128(bias_q8.as_mut_ptr() as *mut __m128i, n0);
    _mm_storeu_si128(bias_q8.as_mut_ptr().add(8) as *mut __m128i, n1);
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_dot_grad_i8_int(probs_q12: &[u16; 16], sym: usize, row: &[i8; 16]) -> f32 {
    let oh = &ONE_HOT_4096[sym & 15];
    let g0 = _mm_sub_epi16(
        _mm_loadu_si128(probs_q12.as_ptr() as *const __m128i),
        _mm_loadu_si128(oh.as_ptr() as *const __m128i),
    );
    let g1 = _mm_sub_epi16(
        _mm_loadu_si128(probs_q12.as_ptr().add(8) as *const __m128i),
        _mm_loadu_si128(oh.as_ptr().add(8) as *const __m128i),
    );
    let raw = _mm_loadu_si128(row.as_ptr() as *const __m128i);
    let r0 = _mm_cvtepi8_epi16(raw);
    let r1 = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(raw));

    let s4 = _mm_add_epi32(_mm_madd_epi16(g0, r0), _mm_madd_epi16(g1, r1));
    let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    let total = _mm_cvtsi128_si32(s1);
    (total as f32) * GRAD_DOT_INV_SCALE
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_add_scaled_16(dst: &mut [f32; 16], src: &[f32; 16], w: f32) {
    let vw = _mm_set1_ps(w);
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    for k in 0..4 {
        let off = k * 4;
        let d = _mm_add_ps(_mm_loadu_ps(dp.add(off)), _mm_mul_ps(_mm_loadu_ps(sp.add(off)), vw));
        _mm_storeu_ps(dp.add(off), d);
    }
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_dot_f32_i8_16(g: &[f32; 16], v: &[i8; 16]) -> f32 {
    let raw = _mm_loadu_si128(v.as_ptr() as *const __m128i);
    let lo16 = _mm_cvtepi8_epi16(raw);
    let hi16 = _mm_cvtepi8_epi16(_mm_srli_si128::<8>(raw));
    let f0 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(lo16));
    let f1 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(lo16)));
    let f2 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(hi16));
    let f3 = _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(hi16)));
    let gp = g.as_ptr();
    let p0 = _mm_mul_ps(_mm_loadu_ps(gp), f0);
    let p1 = _mm_mul_ps(_mm_loadu_ps(gp.add(4)), f1);
    let p2 = _mm_mul_ps(_mm_loadu_ps(gp.add(8)), f2);
    let p3 = _mm_mul_ps(_mm_loadu_ps(gp.add(12)), f3);
    sse41_sum4_tree(p0, p1, p2, p3) * Q_INV_SCALE
}

#[target_feature(enable = "sse4.1")]
unsafe fn sse41_update_bias_row(row: &mut [f32; 16], g: &[f32; 16], lr: f32, decay: f32) {
    let vdec = _mm_set1_ps(decay);
    let vlr = _mm_set1_ps(lr);
    let rp = row.as_mut_ptr();
    let gp = g.as_ptr();
    for k in 0..4 {
        let off = k * 4;
        let n = _mm_sub_ps(
            _mm_mul_ps(_mm_loadu_ps(rp.add(off)), vdec),
            _mm_mul_ps(_mm_loadu_ps(gp.add(off)), vlr),
        );
        _mm_storeu_ps(rp.add(off), n);
    }
}

/* ============================== Hoisted AVX2 Kernel ============================== */

/// Zero-sized kernel for block-level hoisted AVX2 loops (eliminates per-nibble CPUID checks
/// and allows LLVM to inline every AVX2 intrinsic directly into the rANS inner loop).
pub(crate) struct Avx2Kernel;

impl super::SimdKernel for Avx2Kernel {
    #[inline(always)]
    fn mix_fw_3_i8_to_i16(
        r0: &[i8; 16],
        r1: &[i8; 16],
        r2: &[i8; 16],
        gw: &[i8; 3],
        bias_q8: &[i16; 16],
        out_q8: &mut [i16; 16],
    ) {
        unsafe { avx2_mix_fw_3_i8_to_i16(r0, r1, r2, gw, bias_q8, out_q8) }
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
        unsafe { avx2_mix_fw_5_i8_to_i16(r0, r1, r2, r3, r4, gw, bias_q8, out_q8) }
    }

    #[inline(always)]
    fn softmax_quantize_i16(
        logits_q8: &[i16; 16],
        probs_q12: &mut [u16; 16],
        cum: &mut [u16; 17],
    ) {
        unsafe { avx2_softmax_quantize_i16(logits_q8, probs_q12, cum) }
    }

    #[inline(always)]
    fn rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
        unsafe { avx2_rans_find_sym(cum, v) }
    }

    #[inline(always)]
    fn update_i8_row_int(row: &mut [i8; 16], probs_q12: &[u16; 16], sym: usize, lr_q4: i16) {
        unsafe { avx2_update_i8_row_int(row, probs_q12, sym, lr_q4) }
    }

    #[inline(always)]
    fn update_bias_row_int(
        bias_q8: &mut [i16; 16],
        probs_q12: &[u16; 16],
        sym: usize,
        lr_bias_q8: i16,
    ) {
        unsafe { avx2_update_bias_row_int(bias_q8, probs_q12, sym, lr_bias_q8) }
    }

    #[inline(always)]
    fn dot_grad_i8_int(probs_q12: &[u16; 16], sym: usize, row: &[i8; 16]) -> f32 {
        unsafe { avx2_dot_grad_i8_int(probs_q12, sym, row) }
    }
}

/* ============================== Runtime Dispatch ============================== */

#[inline]
pub(crate) fn mix_fw_5_i8_to_f32(
    rows: [&[i8; 16]; 5],
    gw: [i8; 5],
    bias: &[f32; 16],
) -> [f32; 16] {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_mix_fw_5_i8_to_f32(rows, gw, bias) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_mix_fw_5_i8_to_f32(rows, gw, bias) }
    } else {
        scalar::mix_fw_5_i8_to_f32(rows, gw, bias)
    }
}

#[inline]
pub(crate) fn add_scaled_16(dst: &mut [f32; 16], src: &[f32; 16], w: f32) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_add_scaled_16(dst, src, w) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_add_scaled_16(dst, src, w) }
    } else {
        scalar::add_scaled_16(dst, src, w)
    }
}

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
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_backbone_forward_hi(m, p1, p2, p3, p4, h_out, lg_hi) }
    } else {
        scalar::backbone_forward_hi(m, p1, p2, p3, p4, h_out, lg_hi)
    }
}

#[inline]
pub(crate) fn backbone_forward_lo(
    m: &Model,
    h_in: &[f32; 32],
    hi: usize,
    lg_lo: &mut [f32; 16],
) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_backbone_forward_lo(m, h_in, hi, lg_lo) }
    } else {
        scalar::backbone_forward_lo(m, h_in, hi, lg_lo)
    }
}

#[inline]
pub(crate) fn softmax_quantize(logits: &[f32; 16], probs: &mut [f32; 16], cum: &mut [u16; 17]) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_softmax_quantize(logits, probs, cum) }
    } else {
        scalar::softmax_quantize(logits, probs, cum)
    }
}

#[inline]
pub(crate) fn rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_rans_find_sym(cum, v) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_rans_find_sym(cum, v) }
    } else {
        scalar::rans_find_sym(cum, v)
    }
}

#[inline]
pub(crate) fn dot_f32_16(g: &[f32; 16], l: &[f32; 16]) -> f32 {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_dot_f32_16(g, l) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_dot_f32_16(g, l) }
    } else {
        scalar::dot_f32_16(g, l)
    }
}

#[inline]
pub(crate) fn dot_f32_i8_16(g: &[f32; 16], v: &[i8; 16]) -> f32 {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_dot_f32_i8_16(g, v) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_dot_f32_i8_16(g, v) }
    } else {
        scalar::dot_f32_i8_16(g, v)
    }
}

#[inline]
pub(crate) fn update_i8_row(row: &mut [i8; 16], g: &[f32; 16], lr_q: f32, decay: f32) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_update_i8_row(row, g, lr_q, decay) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_update_i8_row(row, g, lr_q, decay) }
    } else {
        scalar::update_i8_row(row, g, lr_q, decay)
    }
}

#[inline]
pub(crate) fn update_bias_row(row: &mut [f32; 16], g: &[f32; 16], lr: f32, decay: f32) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_update_bias_row(row, g, lr, decay) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_update_bias_row(row, g, lr, decay) }
    } else {
        scalar::update_bias_row(row, g, lr, decay)
    }
}

#[inline]
pub(crate) fn mix_fw_3_i8_to_i16(
    r0: &[i8; 16],
    r1: &[i8; 16],
    r2: &[i8; 16],
    gw: &[i8; 3],
    bias_q8: &[i16; 16],
    out_q8: &mut [i16; 16],
) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_mix_fw_3_i8_to_i16(r0, r1, r2, gw, bias_q8, out_q8) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_mix_fw_3_i8_to_i16(r0, r1, r2, gw, bias_q8, out_q8) }
    } else {
        scalar::mix_fw_3_i8_to_i16(r0, r1, r2, gw, bias_q8, out_q8)
    }
}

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
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_mix_fw_5_i8_to_i16(r0, r1, r2, r3, r4, gw, bias_q8, out_q8) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_mix_fw_5_i8_to_i16(r0, r1, r2, r3, r4, gw, bias_q8, out_q8) }
    } else {
        scalar::mix_fw_5_i8_to_i16(r0, r1, r2, r3, r4, gw, bias_q8, out_q8)
    }
}

#[inline]
pub(crate) fn softmax_quantize_i16(
    logits_q8: &[i16; 16],
    probs_q12: &mut [u16; 16],
    cum: &mut [u16; 17],
) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_softmax_quantize_i16(logits_q8, probs_q12, cum) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_softmax_quantize_i16(logits_q8, probs_q12, cum) }
    } else {
        scalar::softmax_quantize_i16(logits_q8, probs_q12, cum)
    }
}

#[inline]
pub(crate) fn update_i8_row_int(
    row: &mut [i8; 16],
    probs_q12: &[u16; 16],
    sym: usize,
    lr_q4: i16,
) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_update_i8_row_int(row, probs_q12, sym, lr_q4) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_update_i8_row_int(row, probs_q12, sym, lr_q4) }
    } else {
        scalar::update_i8_row_int(row, probs_q12, sym, lr_q4)
    }
}

#[inline]
pub(crate) fn update_bias_row_int(
    bias_q8: &mut [i16; 16],
    probs_q12: &[u16; 16],
    sym: usize,
    lr_bias_q8: i16,
) {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_update_bias_row_int(bias_q8, probs_q12, sym, lr_bias_q8) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_update_bias_row_int(bias_q8, probs_q12, sym, lr_bias_q8) }
    } else {
        scalar::update_bias_row_int(bias_q8, probs_q12, sym, lr_bias_q8)
    }
}

#[inline]
pub(crate) fn dot_grad_i8_int(probs_q12: &[u16; 16], sym: usize, row: &[i8; 16]) -> f32 {
    if is_x86_feature_detected!("avx2") {
        unsafe { avx2_dot_grad_i8_int(probs_q12, sym, row) }
    } else if is_x86_feature_detected!("sse4.1") {
        unsafe { sse41_dot_grad_i8_int(probs_q12, sym, row) }
    } else {
        scalar::dot_grad_i8_int(probs_q12, sym, row)
    }
}
