//! Portable deterministic scalar reference implementation of NeonFW-SLM v2 kernels.

#![allow(dead_code)]

use crate::engine::TFREQ;
use crate::model::Model;

pub(crate) const EXP_A: f32 = 12_102_203.0;
pub(crate) const EXP_B: i32 = 1_064_866_805;
pub(crate) const Q_INV_SCALE: f32 = 1.0 / 24.0;
pub(crate) const MIX_INV_SCALE: f32 = 1.0 / 384.0;
pub(crate) const GRAD_DOT_INV_SCALE: f32 = Q_INV_SCALE / 4096.0;

/// 256-entry L1-resident (512-byte) Q12 lookup table for `exp(-i / 32.0)`, clamped to `>= 1`.
/// Indexed by `diff >> 3` where `diff = clamp(max_q8 - x_q8, 0, 2047)` (Q8 logits, 256 = 1.0).
pub(crate) const EXP_LUT_Q12: [u16; 256] = [
    4096, 3970, 3848, 3729, 3615, 3503, 3396, 3291, 3190, 3092, 2997, 2904, 2815, 2729, 2645, 2563,
    2484, 2408, 2334, 2262, 2192, 2125, 2060, 1996, 1935, 1875, 1818, 1762, 1707, 1655, 1604, 1555,
    1507, 1460, 1416, 1372, 1330, 1289, 1249, 1211, 1174, 1137, 1102, 1069, 1036, 1004,  973,  943,
     914,  886,  859,  832,  807,  782,  758,  734,  712,  690,  669,  648,  628,  609,  590,  572,
     554,  537,  521,  505,  489,  474,  460,  445,  432,  418,  406,  393,  381,  369,  358,  347,
     336,  326,  316,  306,  297,  288,  279,  270,  262,  254,  246,  238,  231,  224,  217,  210,
     204,  198,  192,  186,  180,  174,  169,  164,  159,  154,  149,  145,  140,  136,  132,  128,
     124,  120,  116,  113,  109,  106,  103,   99,   96,   93,   90,   88,   85,   82,   80,   77,
      75,   73,   70,   68,   66,   64,   62,   60,   58,   57,   55,   53,   52,   50,   48,   47,
      46,   44,   43,   41,   40,   39,   38,   37,   35,   34,   33,   32,   31,   30,   29,   28,
      28,   27,   26,   25,   24,   24,   23,   22,   21,   21,   20,   20,   19,   18,   18,   17,
      17,   16,   16,   15,   15,   14,   14,   13,   13,   13,   12,   12,   12,   11,   11,   10,
      10,   10,   10,    9,    9,    9,    8,    8,    8,    8,    7,    7,    7,    7,    7,    6,
       6,    6,    6,    6,    5,    5,    5,    5,    5,    5,    5,    4,    4,    4,    4,    4,
       4,    4,    4,    3,    3,    3,    3,    3,    3,    3,    3,    3,    3,    2,    2,    2,
       2,    2,    2,    2,    2,    2,    2,    2,    2,    2,    2,    2,    2,    2,    1,    1,
];

const fn make_one_hot_4096() -> [[i16; 16]; 16] {
    let mut table = [[0i16; 16]; 16];
    let mut i = 0;
    while i < 16 {
        table[i][i] = 4096;
        i += 1;
    }
    table
}

/// Branchless one-hot Q12 target vectors (512 bytes, L1-resident) for integer cross-entropy SGD.
pub(crate) const ONE_HOT_4096: [[i16; 16]; 16] = make_one_hot_4096();

#[inline(always)]
fn fast_exp_f32(x: f32) -> f32 {
    let xc = if x < -10.0 { -10.0 } else { x };
    let i = ((xc * EXP_A) as i32).wrapping_add(EXP_B);
    f32::from_bits(i as u32)
}

#[inline(always)]
fn fast_silu_f32(x: f32) -> f32 {
    let nx = (-x).min(10.0).max(-10.0);
    let i = ((nx * EXP_A) as i32).wrapping_add(EXP_B);
    let ex = f32::from_bits(i as u32);
    x / (1.0 + ex)
}

/// Tree-sum of 16 f32 values matching 4-wide (NEON/SSE) and 8-wide (AVX2) SIMD reductions.
#[inline(always)]
fn sum16_tree(v: &[f32; 16]) -> f32 {
    let s0 = (v[0] + v[8]) + (v[4] + v[12]);
    let s1 = (v[1] + v[9]) + (v[5] + v[13]);
    let s2 = (v[2] + v[10]) + (v[6] + v[14]);
    let s3 = (v[3] + v[11]) + (v[7] + v[15]);
    (s0 + s2) + (s1 + s3)
}

#[inline]
pub(crate) fn mix_fw_5_i8_to_f32(
    rows: [&[i8; 16]; 5],
    gw: [i8; 5],
    bias: &[f32; 16],
) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    let g0 = gw[0] as i16;
    let g1 = gw[1] as i16;
    let g2 = gw[2] as i16;
    let g3 = gw[3] as i16;
    let g4 = gw[4] as i16;
    for i in 0..16 {
        let mut a = (rows[0][i] as i16) * g0;
        a += (rows[1][i] as i16) * g1;
        a += (rows[2][i] as i16) * g2;
        a += (rows[3][i] as i16) * g3;
        a += (rows[4][i] as i16) * g4;
        out[i] = bias[i] + (a as f32) * MIX_INV_SCALE;
    }
    out
}

#[inline]
pub(crate) fn add_scaled_16(dst: &mut [f32; 16], src: &[f32; 16], w: f32) {
    for i in 0..16 {
        dst[i] = dst[i] + src[i] * w;
    }
}

#[inline]
fn matvec_32x16(h: &[f32; 32], wt: &[f32; 32 * 16], b: &[f32; 16], out: &mut [f32; 16]) {
    *out = *b;
    for j in 0..32 {
        let hj = h[j];
        let w = &wt[j * 16..(j + 1) * 16];
        for k in 0..16 {
            out[k] = out[k] + w[k] * hj;
        }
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
    let delta = p1.wrapping_sub(p2) & 255;
    let a = &m.fe1.0[p1 * 32..(p1 + 1) * 32];
    let b = &m.fe2.0[p2 * 32..(p2 + 1) * 32];
    let c = &m.fe3.0[p3 * 32..(p3 + 1) * 32];
    let d = &m.fe4.0[p4 * 32..(p4 + 1) * 32];
    let e = &m.fed.0[delta * 32..(delta + 1) * 32];
    for i in 0..32 {
        let s = (a[i] + b[i]) + (c[i] + (d[i] + e[i]));
        h_out[i] = fast_silu_f32(s);
    }
    matvec_32x16(h_out, &m.hi_wt.0, &m.hi_b.0, lg_hi);
}

#[inline]
pub(crate) fn backbone_forward_lo(
    m: &Model,
    h_in: &[f32; 32],
    hi: usize,
    lg_lo: &mut [f32; 16],
) {
    let he = &m.hi_emb.0[hi * 32..(hi + 1) * 32];
    let mut g = [0.0f32; 32];
    for i in 0..32 {
        g[i] = fast_silu_f32(h_in[i] + he[i]);
    }
    matvec_32x16(&g, &m.lo_wt.0, &m.lo_b.0, lg_lo);
}

#[inline]
pub(crate) fn softmax_quantize(logits: &[f32; 16], probs: &mut [f32; 16], cum: &mut [u16; 17]) {
    let mut mx = logits[0];
    for &x in &logits[1..] {
        if x > mx {
            mx = x;
        }
    }
    let mut e = [0.0f32; 16];
    for i in 0..16 {
        e[i] = fast_exp_f32(logits[i] - mx);
    }
    let sum = sum16_tree(&e);
    let inv = 1.0f32 / sum;
    for i in 0..16 {
        probs[i] = e[i] * inv;
    }
    let scale = inv * ((TFREQ - 32) as f32);
    cum[0] = 0;
    let mut acc = 0u16;
    for i in 0..15 {
        let q = 1u16 + ((e[i] * scale) as u16);
        acc = acc.wrapping_add(q);
        cum[i + 1] = acc;
    }
    cum[16] = TFREQ as u16;
}

#[inline]
pub(crate) fn rans_find_sym(cum: &[u16; 17], v: u32) -> usize {
    let vu = v as u16;
    let mut sym = 0usize;
    for i in 1..16 {
        sym += (vu >= cum[i]) as usize;
    }
    sym
}

#[inline]
pub(crate) fn dot_f32_16(g: &[f32; 16], l: &[f32; 16]) -> f32 {
    let mut prod = [0.0f32; 16];
    for i in 0..16 {
        prod[i] = g[i] * l[i];
    }
    sum16_tree(&prod)
}

#[inline]
pub(crate) fn dot_f32_i8_16(g: &[f32; 16], v: &[i8; 16]) -> f32 {
    let mut prod = [0.0f32; 16];
    for i in 0..16 {
        prod[i] = g[i] * (v[i] as f32);
    }
    sum16_tree(&prod) * Q_INV_SCALE
}

#[inline]
pub(crate) fn update_i8_row(row: &mut [i8; 16], g: &[f32; 16], lr_q: f32, decay: f32) {
    for i in 0..16 {
        let r = (row[i] as f32) * decay - g[i] * lr_q;
        let q = (r.round_ties_even() as i32).clamp(-128, 127);
        row[i] = q as i8;
    }
}

#[inline]
pub(crate) fn update_bias_row(row: &mut [f32; 16], g: &[f32; 16], lr: f32, decay: f32) {
    for i in 0..16 {
        row[i] = row[i] * decay - g[i] * lr;
    }
}

/* ==================== Pure-Integer / Fixed-Point 16-Lane Kernels ==================== */

#[inline]
pub(crate) fn mix_fw_3_i8_to_i16(
    r0: &[i8; 16],
    r1: &[i8; 16],
    r2: &[i8; 16],
    gw: &[i8; 3],
    bias_q8: &[i16; 16],
    out_q8: &mut [i16; 16],
) {
    let g0 = gw[0] as i16;
    let g1 = gw[1] as i16;
    let g2 = gw[2] as i16;
    for i in 0..16 {
        let mut a = (r0[i] as i16).wrapping_mul(g0);
        a = a.wrapping_add((r1[i] as i16).wrapping_mul(g1));
        a = a.wrapping_add((r2[i] as i16).wrapping_mul(g2));
        out_q8[i] = bias_q8[i].saturating_add(a >> 1);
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
    let g0 = gw[0] as i16;
    let g1 = gw[1] as i16;
    let g2 = gw[2] as i16;
    let g3 = gw[3] as i16;
    let g4 = gw[4] as i16;
    for i in 0..16 {
        let mut a = (r0[i] as i16).wrapping_mul(g0);
        a = a.wrapping_add((r1[i] as i16).wrapping_mul(g1));
        a = a.wrapping_add((r2[i] as i16).wrapping_mul(g2));
        a = a.wrapping_add((r3[i] as i16).wrapping_mul(g3));
        a = a.wrapping_add((r4[i] as i16).wrapping_mul(g4));
        out_q8[i] = bias_q8[i].saturating_add(a >> 1);
    }
}

#[inline]
pub(crate) fn softmax_quantize_i16(
    logits_q8: &[i16; 16],
    probs_q12: &mut [u16; 16],
    cum: &mut [u16; 17],
) {
    let mut mx = logits_q8[0];
    for &x in &logits_q8[1..] {
        if x > mx {
            mx = x;
        }
    }

    let mut e = [0u16; 16];
    let mut sum = 0u32;
    for i in 0..16 {
        let diff = mx.saturating_sub(logits_q8[i]).clamp(0, 2047);
        let v = EXP_LUT_Q12[(diff >> 3) as usize];
        e[i] = v;
        sum += v as u32;
    }

    // sum >= 4096 + 15 = 4111, so both reciprocals strictly fit in u16 (<= 65296).
    let recip_p = ((4096u32 << 16) / sum) as u32;
    let recip_q = (((TFREQ - 32) << 16) / sum) as u32;

    cum[0] = 0;
    let mut acc = 0u16;
    for i in 0..16 {
        let p = ((e[i] as u32 * recip_p) >> 16) as u16;
        probs_q12[i] = if p < 1 { 1 } else { p };
        if i < 15 {
            let q = 1u16 + (((e[i] as u32 * recip_q) >> 16) as u16);
            acc = acc.wrapping_add(q);
            cum[i + 1] = acc;
        }
    }
    cum[16] = TFREQ as u16;
}

#[inline]
pub(crate) fn update_i8_row_int(
    row: &mut [i8; 16],
    probs_q12: &[u16; 16],
    sym: usize,
    lr_q4: i16,
) {
    let oh = &ONE_HOT_4096[sym & 15];
    let lr = lr_q4 as i32;
    for i in 0..16 {
        let grad = (probs_q12[i] as i16).wrapping_sub(oh[i]);
        let step = (((grad as i32) * lr + 2048) >> 12).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let r = row[i] as i16;
        let updated = r.saturating_sub(step);
        row[i] = updated.clamp(-127, 127) as i8;
    }
}

#[inline]
pub(crate) fn update_bias_row_int(
    bias_q8: &mut [i16; 16],
    probs_q12: &[u16; 16],
    sym: usize,
    lr_bias_q8: i16,
) {
    let oh = &ONE_HOT_4096[sym & 15];
    let lr = lr_bias_q8 as i32;
    for i in 0..16 {
        let grad = (probs_q12[i] as i16).wrapping_sub(oh[i]);
        let step = (((grad as i32) * lr + 2048) >> 12).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
        let b = bias_q8[i];
        let decayed = b.wrapping_sub((((b as i32) + 128) >> 8) as i16);
        bias_q8[i] = decayed.saturating_sub(step).clamp(-2048, 2048);
    }
}

#[inline]
pub(crate) fn dot_grad_i8_int(probs_q12: &[u16; 16], sym: usize, row: &[i8; 16]) -> f32 {
    let oh = &ONE_HOT_4096[sym & 15];
    let mut acc = 0i32;
    for i in 0..16 {
        let grad = (probs_q12[i] as i16).wrapping_sub(oh[i]) as i32;
        acc += grad * (row[i] as i32);
    }
    (acc as f32) * GRAD_DOT_INV_SCALE
}
