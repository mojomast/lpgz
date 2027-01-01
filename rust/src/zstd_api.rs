//! Drop-in replacement for the Rust `zstd` crate API backed by the LPGZ neural codec.

use std::io::{self, Read, Write};

use crate::engine::{self, CompressOptions, WorkerContext};
use crate::gpu::Backend;
use crate::model::Model;

/// Default compression level (matches `zstd::DEFAULT_COMPRESSION_LEVEL`).
pub const DEFAULT_COMPRESSION_LEVEL: i32 = 3;

/// Compress all bytes read from `source` into a single LPZF frame.
pub fn encode_all<R: Read>(mut source: R, level: i32) -> io::Result<Vec<u8>> {
    let mut input = Vec::new();
    source.read_to_end(&mut input)?;
    bulk::compress(&input, level)
}

/// Decompress a single LPZF frame read from `source`.
pub fn decode_all<R: Read>(mut source: R) -> io::Result<Vec<u8>> {
    let mut input = Vec::new();
    source.read_to_end(&mut input)?;
    engine::decompress_frame(Model::default_embedded(), &input)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

/// Bulk (in-memory slice/buffer) compression and decompression API.
pub mod bulk {
    use super::*;

    /// Compress `data` into a newly allocated `Vec<u8>`.
    pub fn compress(data: &[u8], level: i32) -> io::Result<Vec<u8>> {
        let opts = CompressOptions {
            level,
            ..CompressOptions::default()
        };
        engine::compress_frame(Model::default_embedded(), data, &opts)
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))
    }

    /// Decompress `data`, enforcing `capacity` as the maximum allowed output size.
    pub fn decompress(data: &[u8], capacity: usize) -> io::Result<Vec<u8>> {
        if let Some(expected) = engine::frame_content_size(data) {
            if expected > capacity as u64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "destination buffer too small: frame requires {} bytes, capacity is {}",
                        expected, capacity
                    ),
                ));
            }
        }
        let out = engine::decompress_frame(Model::default_embedded(), data)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        if out.len() > capacity {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "destination buffer too small: decoded {} bytes, capacity is {}",
                    out.len(),
                    capacity
                ),
            ));
        }
        Ok(out)
    }

    /// Reusable bulk compressor holding a `WorkerContext` and model reference.
    pub struct Compressor<'a> {
        model: &'a Model,
        ctx: WorkerContext,
        opts: CompressOptions,
    }

    impl<'a> Compressor<'a> {
        /// Create a new compressor using the default embedded neural model.
        pub fn new(level: i32) -> io::Result<Self> {
            Ok(Self {
                model: Model::default_embedded(),
                ctx: WorkerContext::new(),
                opts: CompressOptions {
                    level,
                    ..CompressOptions::default()
                },
            })
        }

        /// Create a new compressor using an explicit model reference.
        pub fn with_model(model: &'a Model, level: i32) -> io::Result<Self> {
            Ok(Self {
                model,
                ctx: WorkerContext::new(),
                opts: CompressOptions {
                    level,
                    ..CompressOptions::default()
                },
            })
        }

        /// Return the active pretrained backbone's numeric model identifier.
        pub fn model_id(&self) -> u32 {
            self.model.model_id()
        }

        /// Select the execution backend (`Auto`, `CpuOnly`, `Metal`, `Cuda`, `Rocm`).
        pub fn set_backend(&mut self, b: Backend) {
            self.opts.backend = b;
        }

        /// Set worker thread count (`0` = automatic).
        pub fn set_threads(&mut self, threads: usize) {
            self.opts.threads = threads;
        }

        /// Update the compression level.
        pub fn set_compression_level(&mut self, level: i32) {
            self.opts.level = level;
        }

        /// Compress `source` into a newly allocated `Vec<u8>`.
        pub fn compress(&mut self, source: &[u8]) -> io::Result<Vec<u8>> {
            engine::compress_frame_with_ctx(self.model, &mut self.ctx, source, &self.opts)
                .map_err(|e| io::Error::new(io::ErrorKind::Other, e))
        }

        /// Compress `source` directly into `destination`, returning bytes written.
        pub fn compress_to_buffer(
            &mut self,
            source: &[u8],
            destination: &mut [u8],
        ) -> io::Result<usize> {
            let compressed = self.compress(source)?;
            if compressed.len() > destination.len() {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    format!(
                        "destination buffer too small: need {} bytes, got {}",
                        compressed.len(),
                        destination.len()
                    ),
                ));
            }
            destination[..compressed.len()].copy_from_slice(&compressed);
            Ok(compressed.len())
        }
    }

    /// Reusable bulk decompressor holding a `WorkerContext` and model reference.
    pub struct Decompressor<'a> {
        model: &'a Model,
        ctx: WorkerContext,
    }

    impl<'a> Decompressor<'a> {
        /// Create a new decompressor using the default embedded neural model.
        pub fn new() -> io::Result<Self> {
            Ok(Self {
                model: Model::default_embedded(),
                ctx: WorkerContext::new(),
            })
        }

        /// Create a new decompressor using an explicit model reference.
        pub fn with_model(model: &'a Model) -> io::Result<Self> {
            Ok(Self {
                model,
                ctx: WorkerContext::new(),
            })
        }

        /// Return the active pretrained backbone's numeric model identifier.
        pub fn model_id(&self) -> u32 {
            self.model.model_id()
        }

        /// Decompress `source`, enforcing `capacity` as the maximum allowed output size.
        pub fn decompress(&mut self, source: &[u8], capacity: usize) -> io::Result<Vec<u8>> {
            if let Some(expected) = engine::frame_content_size(source) {
                if expected > capacity as u64 {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "destination buffer too small: frame requires {} bytes, capacity is {}",
                            expected, capacity
                        ),
                    ));
                }
            }
            let out = engine::decompress_frame_with_ctx(self.model, &mut self.ctx, source)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if out.len() > capacity {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "destination buffer too small: decoded {} bytes, capacity is {}",
                        out.len(),
                        capacity
                    ),
                ));
            }
            Ok(out)
        }

        /// Decompress `source` directly into `destination`, returning bytes written.
        pub fn decompress_to_buffer(
            &mut self,
            source: &[u8],
            destination: &mut [u8],
        ) -> io::Result<usize> {
            let decoded = self.decompress(source, destination.len())?;
            destination[..decoded.len()].copy_from_slice(&decoded);
            Ok(decoded.len())
        }
    }
}

/// Streaming (`Read` / `Write`) compression and decompression API.
pub mod stream {
    use super::*;

    /// Compress all data from `source` and write the resulting frame to `destination`.
    pub fn copy_encode<R: Read, W: Write>(
        mut source: R,
        mut destination: W,
        level: i32,
    ) -> io::Result<()> {
        let mut input = Vec::new();
        source.read_to_end(&mut input)?;
        let compressed = bulk::compress(&input, level)?;
        destination.write_all(&compressed)?;
        destination.flush()
    }

    /// Decompress a frame from `source` and write the decoded bytes to `destination`.
    pub fn copy_decode<R: Read, W: Write>(
        mut source: R,
        mut destination: W,
    ) -> io::Result<()> {
        let mut input = Vec::new();
        source.read_to_end(&mut input)?;
        let decoded = engine::decompress_frame(Model::default_embedded(), &input)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        destination.write_all(&decoded)?;
        destination.flush()
    }

    /// Streaming encoder implementing `std::io::Write`.
    ///
    /// Call [`Encoder::finish`] (or wrap with [`Encoder::auto_finish`]) to emit
    /// the compressed frame to the underlying writer.
    pub struct Encoder<'a, W: Write> {
        writer: Option<W>,
        buffer: Vec<u8>,
        model: &'a Model,
        ctx: WorkerContext,
        opts: CompressOptions,
        finished: bool,
    }

    impl<'a, W: Write> Encoder<'a, W> {
        /// Create a new streaming encoder writing to `writer`.
        pub fn new(writer: W, level: i32) -> io::Result<Self> {
            Ok(Self {
                writer: Some(writer),
                buffer: Vec::new(),
                model: Model::default_embedded(),
                ctx: WorkerContext::new(),
                opts: CompressOptions {
                    level,
                    ..CompressOptions::default()
                },
                finished: false,
            })
        }

        /// Create a new streaming encoder with an explicit model reference.
        pub fn with_model(writer: W, model: &'a Model, level: i32) -> io::Result<Self> {
            Ok(Self {
                writer: Some(writer),
                buffer: Vec::new(),
                model,
                ctx: WorkerContext::new(),
                opts: CompressOptions {
                    level,
                    ..CompressOptions::default()
                },
                finished: false,
            })
        }

        /// Select the execution backend.
        pub fn set_backend(&mut self, b: Backend) -> &mut Self {
            self.opts.backend = b;
            self
        }

        /// Set worker thread count (`0` = automatic).
        pub fn set_threads(&mut self, threads: usize) -> &mut Self {
            self.opts.threads = threads;
            self
        }

        /// Emit the compressed frame to the underlying writer without consuming `self`.
        pub fn do_finish(&mut self) -> io::Result<()> {
            if self.finished {
                return Ok(());
            }
            let compressed = engine::compress_frame_with_ctx(
                self.model,
                &mut self.ctx,
                &self.buffer,
                &self.opts,
            )
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
            if let Some(writer) = self.writer.as_mut() {
                writer.write_all(&compressed)?;
                writer.flush()?;
            }
            self.buffer.clear();
            self.finished = true;
            Ok(())
        }

        /// Finish compression and return the underlying writer.
        pub fn finish(mut self) -> io::Result<W> {
            self.do_finish()?;
            self.writer.take().ok_or_else(|| {
                io::Error::new(io::ErrorKind::Other, "encoder writer already consumed")
            })
        }

        /// Wrap this encoder so it automatically finishes on `Drop`.
        pub fn auto_finish(self) -> AutoFinishEncoder<'a, W> {
            AutoFinishEncoder { inner: Some(self) }
        }
    }

    impl<'a, W: Write> Write for Encoder<'a, W> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            if self.finished {
                return Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "cannot write to a finished Encoder",
                ));
            }
            self.buffer.extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            if let Some(writer) = self.writer.as_mut() {
                writer.flush()?;
            }
            Ok(())
        }
    }

    /// Wrapper around [`Encoder`] that finalizes the frame when dropped.
    pub struct AutoFinishEncoder<'a, W: Write> {
        inner: Option<Encoder<'a, W>>,
    }

    impl<'a, W: Write> AutoFinishEncoder<'a, W> {
        /// Consume the wrapper, finishing the stream and returning the underlying writer.
        pub fn into_inner(mut self) -> io::Result<W> {
            match self.inner.take() {
                Some(enc) => enc.finish(),
                None => Err(io::Error::new(
                    io::ErrorKind::Other,
                    "encoder already finished",
                )),
            }
        }
    }

    impl<'a, W: Write> Write for AutoFinishEncoder<'a, W> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            match self.inner.as_mut() {
                Some(enc) => enc.write(buf),
                None => Err(io::Error::new(
                    io::ErrorKind::BrokenPipe,
                    "encoder already finished",
                )),
            }
        }

        fn flush(&mut self) -> io::Result<()> {
            match self.inner.as_mut() {
                Some(enc) => enc.flush(),
                None => Ok(()),
            }
        }
    }

    impl<'a, W: Write> Drop for AutoFinishEncoder<'a, W> {
        fn drop(&mut self) {
            if let Some(mut enc) = self.inner.take() {
                let _ = enc.do_finish();
            }
        }
    }

    /// Streaming decoder implementing `std::io::Read`.
    pub struct Decoder<'a, R: Read> {
        reader: R,
        model: &'a Model,
        ctx: WorkerContext,
        decoded: Option<Vec<u8>>,
        pos: usize,
    }

    impl<'a, R: Read> Decoder<'a, R> {
        /// Create a new streaming decoder reading from `reader`.
        pub fn new(reader: R) -> io::Result<Self> {
            Ok(Self {
                reader,
                model: Model::default_embedded(),
                ctx: WorkerContext::new(),
                decoded: None,
                pos: 0,
            })
        }

        /// Create a new streaming decoder with an explicit model reference.
        pub fn with_model(reader: R, model: &'a Model) -> io::Result<Self> {
            Ok(Self {
                reader,
                model,
                ctx: WorkerContext::new(),
                decoded: None,
                pos: 0,
            })
        }

        /// Consume the decoder and return the underlying reader.
        pub fn finish(self) -> R {
            self.reader
        }
    }

    impl<'a, R: Read> Read for Decoder<'a, R> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            if self.decoded.is_none() {
                let mut compressed = Vec::new();
                self.reader.read_to_end(&mut compressed)?;
                let out = engine::decompress_frame_with_ctx(self.model, &mut self.ctx, &compressed)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                self.decoded = Some(out);
                self.pos = 0;
            }
            let data = self.decoded.as_ref().unwrap();
            let remaining = data.len().saturating_sub(self.pos);
            if remaining == 0 {
                return Ok(0);
            }
            let n = remaining.min(buf.len());
            buf[..n].copy_from_slice(&data[self.pos..self.pos + n]);
            self.pos += n;
            Ok(n)
        }
    }
}
