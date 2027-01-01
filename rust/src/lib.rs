//! LPGZ — AI-only lossless compressor with drop-in `zstd` Rust and C APIs.

pub mod c_abi;
pub mod container;
pub mod engine;
pub mod gpu;
pub mod hybrid;
pub mod model;
pub mod simd;
pub mod zstd_api;

pub use model::{Model, NeuralBackbone};
pub use zstd_api::stream::{AutoFinishEncoder, Decoder, Encoder};
pub use zstd_api::{bulk, decode_all, encode_all, stream, DEFAULT_COMPRESSION_LEVEL};
