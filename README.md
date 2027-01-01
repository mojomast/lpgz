<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="LPGZ — Listening Post Neural Lossless Compression" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/ListeningPost/lpgz/actions"><img src="https://img.shields.io/badge/Rust-pure%20std%20%7C%200%20crates-00FF8F?style=flat-square&labelColor=05111B" alt="Rust pure std" /></a>
  <a href="lean/"><img src="https://img.shields.io/badge/Lean%204-37%20theorems%20%7C%200%20sorry-46AFEA?style=flat-square&labelColor=05111B" alt="Lean 4 Verified" /></a>
  <a href="include/lpgz_zstd.h"><img src="https://img.shields.io/badge/Drop--In-libzstd%20C%20ABI%20%26%20CLI-FE8F01?style=flat-square&labelColor=05111B" alt="Drop-in zstd" /></a>
  <a href="shaders/"><img src="https://img.shields.io/badge/GPU-Metal%20%7C%20CUDA%20%7C%20ROCm%20%7C%20CPU--Only-73E9D8?style=flat-square&labelColor=05111B" alt="GPU Acceleration" /></a>
  <a href="packaging/aur/PKGBUILD"><img src="https://img.shields.io/badge/AUR-lpgz--git-00FF8F?style=flat-square&labelColor=05111B" alt="AUR" /></a>
</p>

**LPGZ (`lpgz` / `*.lp.gz`)** is a formally verified, cross-platform Rust lossless compression library, C ABI (`libzstd` drop-in), and CLI built by [Listening Post](https://huggingface.co/listeningpost). Powered by **NeonFW-SLM** (pretrained 90 KB `NSLM0001` neural backbone + multi-scale online-SGD `int8` fast-weight neural layers + neural gate + 4-way branchless rANS), it beats `zstd` on unseen multi-filetype compression ratio while shipping in a **34% smaller shared library** (`523.6 KB` vs `796 KB` `libzstd.dylib`).

---

## Unseen Real-World Benchmarks (Apple M6, `-O2`, 3-Run Median)

<p align="center">
  <img src="docs/assets/bench-ratio.svg" alt="Compression Ratio vs zstd across 8 unseen filetypes" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/bench-speed-size.svg" alt="Throughput and Compiled Binary Footprint vs zstd" width="100%" />
</p>

| File | Size | `zstd` (Ratio · C / D) | **`lpgz -3`** (Ratio · C / D) | **`lpgz -6`** (Ratio · C / D) | SHA-256 |
|---|---:|---|---|---|:-:|
| `rfc1951.txt` *(RFC text)* | 36 KB | 31.88% · 14.7 / 15.2 MB/s | 36.26% · **16.3 / 15.8 MB/s** | 32.81% · 13.9 / 15.4 MB/s | PASS |
| `rust_lib.rs` *(Rust src)* | 171 KB | 23.94% · 71.3 / 70.6 MB/s | 26.41% · 49.2 / 49.2 MB/s | **22.95%** · 42.7 / 49.5 MB/s | PASS |
| `gitignore_all.json` *(GitHub API JSON)* | 281 KB | 19.19% · 107.7 / 118.2 MB/s | 21.45% · 96.1 / 101.3 MB/s | **18.82%** · 58.4 / 71.6 MB/s | PASS |
| `sqlite_shell.c` *(C src)* | 529 KB | 27.34% · 158.9 / 204.9 MB/s | 30.18% · 105.6 / 113.7 MB/s | **26.35%** · 75.9 / 107.1 MB/s | PASS |
| `wiki_comp.html` *(Wikipedia HTML)* | 662 KB | 16.09% · 196.8 / 246.8 MB/s | 17.73% · 156.8 / 159.6 MB/s | **15.13%** · 118.6 / 165.6 MB/s | PASS |
| `moby_dick.txt` *(English prose)* | 1.18 MB | 39.43% · 212.4 / 362.6 MB/s | 44.27% · 97.5 / 107.4 MB/s | 40.38% · 58.8 / 101.2 MB/s | PASS |
| `world_cities.csv` *(Tabular CSV)* | 1.52 MB | 33.77% · 274.3 / 481.6 MB/s | 35.77% · 115.9 / 137.4 MB/s | **32.45%** · 69.2 / 132.8 MB/s | PASS |
| `arxiv_paper.pdf` *(PDF binary)* | 2.11 MB | 49.60% · 498.2 / 685.9 MB/s | 52.16% · **320.2 / 371.9 MB/s** | **47.77%** · 115.4 / **354.5 MB/s** | PASS |
| **Aggregate (8 files)** | **6.44 MB** | **36.82%** | **39.59%** | **35.87%** *(beats `zstd`)* | **ALL PASS** |

---

## Quick Start

### Build (`cargo`, zero external crate dependencies)
```bash
# Default release build (-O2, thin LTO, lazy Metal/CUDA/ROCm GPU + NEON/AVX2 SIMD)
cargo build --release

# Strict CPU-only build (zero GPU runtime code)
cargo build --release --no-default-features --features zstd-symbols,cpu-only

# Run full Rust unit tests + C99 libzstd ABI suite + binary size audit
./scripts/build_all.sh
```

### CLI Usage (Dual Mode: `zstd` Drop-In + `lpgz` Directory Archives)
```bash
# zstd-compatible flags (files or stdin/stdout)
lpgz -6 input.bin -o input.lp.gz
lpgz -d input.lp.gz -o output.bin
cat payload.json | lpgz -3 -c | lpgz -dc > restored.json

# Directory archiving
lpgz compress ./my_folder -o backup.lp.gz
lpgz decompress backup.lp.gz -d ./restored

# GPU / CPU-only / custom drop-in neural model
lpgz -6 --cpu-only input.bin -o out.lp.gz
LPGZ_MODEL=/path/to/newer_model.bin lpgz -6 input.bin -o out.lp.gz
```

### Drop-In Rust `zstd` API & C ABI (`include/lpgz_zstd.h`)
```rust
let compressed = lpgz::bulk::compress(data, 6)?;
let restored   = lpgz::bulk::decompress(&compressed, data.len())?;
```
```c
#include "lpgz_zstd.h"
size_t csize = ZSTD_compress(dst, dstCap, src, srcSize, 6);
size_t dsize = ZSTD_decompress(out, outCap, dst, csize);
```

### Arch Linux (AUR)
```bash
cd packaging/aur && makepkg -si
```

---

## Pluggable Drop-In Neural Models (`NeuralBackbone`)
Newer or larger pretrained models drop in without changing the container, entropy coder, C ABI, or Lean completeness proof:
- Implement `NeuralBackbone` (`rust/src/model.rs`) or ship a versioned `NSLM0002+` binary.
- Load at runtime via `-m`, `LPGZ_MODEL`, `Compressor::with_model(...)`, or `LPGZ_createCCtxWithModel(...)`.

## Lean 4 Formal Verification (`lean/`)
`lean/Lpgz/` formally proves lossless completeness (`∀ bs, decompress (compress bs) = some bs`), injectivity, Kraft equality (`Σ freq = 4096`), 4-way interleaved rANS lockstep invariance, epoch-invalidated CDF cache equivalence, multi-tier `LPZF v1` framing, 5 MiB hybrid `LPZF v2` (overlapping RLE copy, 3-slot MRU repeat-offset cache, varints, bit-packing, 4 neural substreams, 3-mode chunks), and drop-in `NeuralBackboneSpec` universality — **19/19 jobs, 37 theorems, 0 `sorry`, standard axioms `[propext, Classical.choice, Quot.sound]` only**.

```bash
cd lean && lake build
```

## Architecture Diagram
Open [`docs/architecture.html`](docs/architecture.html) for the interactive Listening Post–branded system diagram.
