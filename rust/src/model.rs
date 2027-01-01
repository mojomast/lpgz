//! Pretrained NeonBackbone (NSLM0001) model loader and embedded weights.

use std::path::Path;
use std::sync::OnceLock;

/// Versioned magic header for NSLM0001 pretrained backbone models.
pub const MODEL_MAGIC_V1: &[u8; 8] = b"NSLM0001";

/// Numeric model identifier for NSLM0001.
pub const MODEL_ID_V1: u32 = 1;

/// Embedded default pretrained NSLM0001 backbone weights (90,436 bytes).
pub const DEFAULT_MODEL_BYTES: &[u8] = include_bytes!("../../models/neon_slm.bin");

static DEFAULT_MODEL: OnceLock<Model> = OnceLock::new();

/// Pluggable pretrained neural backbone interface for block cold-start warm-up.
///
/// Future model architectures (`NSLM0002+`) implement this trait so they can drop
/// directly into the compression/decompression engine without changing callers.
pub trait NeuralBackbone: Send + Sync {
    /// Numeric model version / identifier (e.g. `1` for `NSLM0001`).
    fn model_id(&self) -> u32;

    /// 8-byte versioned magic header (e.g. `b"NSLM0001"`).
    fn magic(&self) -> &'static [u8; 8];

    /// Forward pass for the high nibble given 4-byte lag context `(p1, p2, p3, p4)`.
    fn forward_hi(
        &self,
        p1: usize,
        p2: usize,
        p3: usize,
        p4: usize,
        h_out: &mut [f32; 32],
        lg_hi: &mut [f32; 16],
    );

    /// Forward pass for the low nibble given hidden state `h_in` and decoded high nibble `hi`.
    fn forward_lo(&self, h_in: &[f32; 32], hi: usize, lg_lo: &mut [f32; 16]);
}

/// 64-byte aligned f32 array wrapper for SIMD-friendly cache line alignment.
#[repr(C, align(64))]
#[derive(Clone)]
pub(crate) struct AlignedF32<const N: usize>(pub [f32; N]);

/// Pre-fused NeonBackbone model weights used during block cold-start warm-up.
#[repr(C, align(64))]
pub struct Model {
    pub(crate) model_id: u32,
    pub(crate) fe1: Box<AlignedF32<{ 256 * 32 }>>,
    pub(crate) fe2: Box<AlignedF32<{ 256 * 32 }>>,
    pub(crate) fe3: Box<AlignedF32<{ 256 * 32 }>>,
    pub(crate) fe4: Box<AlignedF32<{ 256 * 32 }>>,
    pub(crate) fed: Box<AlignedF32<{ 256 * 32 }>>,
    pub(crate) hi_wt: AlignedF32<{ 32 * 16 }>,
    pub(crate) hi_b: AlignedF32<16>,
    pub(crate) hi_emb: AlignedF32<{ 16 * 32 }>,
    pub(crate) lo_wt: AlignedF32<{ 32 * 16 }>,
    pub(crate) lo_b: AlignedF32<16>,
}

fn rd_u32_le(buf: &[u8], off: usize) -> Result<u32, String> {
    if off + 4 > buf.len() {
        return Err("model truncated".to_string());
    }
    Ok(u32::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
    ]))
}

fn read_f32_slice(buf: &[u8], off: usize, count: usize) -> Result<Vec<f32>, String> {
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| "model tensor size overflow".to_string())?;
    let end = off
        .checked_add(byte_len)
        .ok_or_else(|| "model offset overflow".to_string())?;
    if end > buf.len() {
        return Err("model truncated".to_string());
    }
    let mut out = Vec::with_capacity(count);
    for chunk in buf[off..end].chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn fuse_emb(emb: &[f32], fc1_w: &[f32], bias: Option<&[f32]>) -> Box<AlignedF32<{ 256 * 32 }>> {
    let mut out = Box::new(AlignedF32([0.0f32; 256 * 32]));
    for b in 0..256 {
        let e = &emb[b * 16..(b + 1) * 16];
        for j in 0..32 {
            let mut acc = bias.map_or(0.0f32, |bi| bi[j]);
            let w = &fc1_w[j * 16..(j + 1) * 16];
            for i in 0..16 {
                acc += w[i] * e[i];
            }
            out.0[b * 32 + j] = acc;
        }
    }
    out
}

impl Model {
    /// Returns a reference to the lazily-initialized embedded NSLM0001 model.
    pub fn default_embedded() -> &'static Model {
        DEFAULT_MODEL.get_or_init(|| {
            Model::from_bytes(DEFAULT_MODEL_BYTES)
                .expect("embedded models/neon_slm.bin must be a valid NSLM0001 model")
        })
    }

    /// Parses a versioned NSLM model binary from a byte slice.
    ///
    /// Dispatches on the 8-byte magic header (`NSLM0001`, with clean extension
    /// points for future `NSLM0002+` drop-in pretrained models).
    pub fn from_bytes(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 8 {
            return Err("model buffer too small (< 8 bytes)".to_string());
        }
        match &buf[..8] {
            b"NSLM0001" => Self::from_bytes_v1(buf),
            magic => {
                let magic_str = String::from_utf8_lossy(magic);
                Err(format!(
                    "unsupported model magic '{}' (expected 'NSLM0001')",
                    magic_str
                ))
            }
        }
    }

    fn from_bytes_v1(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < 20 {
            return Err("NSLM0001 model header truncated".to_string());
        }
        let d_emb = rd_u32_le(buf, 8)?;
        let d_hid = rd_u32_le(buf, 12)?;
        let n_t = rd_u32_le(buf, 16)?;
        if d_emb != 16 || d_hid != 32 || n_t != 12 {
            return Err(format!(
                "unsupported NSLM0001 dims: d_emb={d_emb}, d_hid={d_hid}, n_t={n_t}"
            ));
        }

        const EXPECTED_COUNTS: [usize; 12] = [
            256 * 16, // 0: emb1
            256 * 16, // 1: emb2
            256 * 16, // 2: emb3
            256 * 16, // 3: emb4
            256 * 16, // 4: emb_delta
            32 * 16,  // 5: fc1_w
            32,       // 6: fc1_b
            16 * 32,  // 7: hi_w
            16,       // 8: hi_b
            16 * 32,  // 9: hi_emb
            16 * 32,  // 10: lo_w
            16,       // 11: lo_b
        ];

        let mut slots: Vec<Vec<f32>> = Vec::with_capacity(12);
        let mut off = 20usize;
        for (idx, &expected) in EXPECTED_COUNTS.iter().enumerate() {
            let nf = rd_u32_le(buf, off)? as usize;
            off += 4;
            if nf != expected {
                return Err(format!(
                    "model slot {idx} length mismatch: got {nf}, expected {expected}"
                ));
            }
            let tensor = read_f32_slice(buf, off, nf)?;
            off += nf * 4;
            slots.push(tensor);
        }

        let fe1 = fuse_emb(&slots[0], &slots[5], Some(&slots[6]));
        let fe2 = fuse_emb(&slots[1], &slots[5], None);
        let fe3 = fuse_emb(&slots[2], &slots[5], None);
        let fe4 = fuse_emb(&slots[3], &slots[5], None);
        let fed = fuse_emb(&slots[4], &slots[5], None);

        let mut hi_wt = AlignedF32([0.0f32; 32 * 16]);
        let mut lo_wt = AlignedF32([0.0f32; 32 * 16]);
        let mut hi_b = AlignedF32([0.0f32; 16]);
        let mut lo_b = AlignedF32([0.0f32; 16]);
        let mut hi_emb = AlignedF32([0.0f32; 16 * 32]);

        for k in 0..16 {
            hi_b.0[k] = slots[8][k];
            lo_b.0[k] = slots[11][k];
            for j in 0..32 {
                hi_wt.0[j * 16 + k] = slots[7][k * 32 + j];
                lo_wt.0[j * 16 + k] = slots[10][k * 32 + j];
            }
        }
        hi_emb.0.copy_from_slice(&slots[9]);

        Ok(Model {
            model_id: MODEL_ID_V1,
            fe1,
            fe2,
            fe3,
            fe4,
            fed,
            hi_wt,
            hi_b,
            hi_emb,
            lo_wt,
            lo_b,
        })
    }

    /// Loads a versioned NSLM model from a file on disk.
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("cannot read model file '{}': {e}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    /// Returns the numeric model identifier (`1` for `NSLM0001`).
    #[inline]
    pub fn model_id(&self) -> u32 {
        self.model_id
    }

    /// Returns the 8-byte versioned magic header for this model.
    #[inline]
    pub fn magic(&self) -> &'static [u8; 8] {
        MODEL_MAGIC_V1
    }
}

impl NeuralBackbone for Model {
    #[inline]
    fn model_id(&self) -> u32 {
        self.model_id
    }

    #[inline]
    fn magic(&self) -> &'static [u8; 8] {
        MODEL_MAGIC_V1
    }

    #[inline]
    fn forward_hi(
        &self,
        p1: usize,
        p2: usize,
        p3: usize,
        p4: usize,
        h_out: &mut [f32; 32],
        lg_hi: &mut [f32; 16],
    ) {
        crate::simd::backbone_forward_hi(self, p1, p2, p3, p4, h_out, lg_hi);
    }

    #[inline]
    fn forward_lo(&self, h_in: &[f32; 32], hi: usize, lg_lo: &mut [f32; 16]) {
        crate::simd::backbone_forward_lo(self, h_in, hi, lg_lo);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_model_implements_neural_backbone() {
        let m: &dyn NeuralBackbone = Model::default_embedded();
        assert_eq!(m.model_id(), MODEL_ID_V1);
        assert_eq!(m.magic(), MODEL_MAGIC_V1);
        let mut h = [0.0f32; 32];
        let mut lg_hi = [0.0f32; 16];
        let mut lg_lo = [0.0f32; 16];
        m.forward_hi(b't' as usize, b'h' as usize, b'e' as usize, b' ' as usize, &mut h, &mut lg_hi);
        m.forward_lo(&h, 6, &mut lg_lo);
        assert!(lg_hi.iter().all(|v| v.is_finite()));
        assert!(lg_lo.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn unknown_model_magic_rejected_cleanly() {
        let err = Model::from_bytes(b"NSLM0099extra_payload_bytes").err().unwrap();
        assert!(err.contains("NSLM0099"));
    }
}
