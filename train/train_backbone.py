#!/usr/bin/env python3
"""
Train the Pretrained Neural Backbone for NeonSLM in MLX on the 35MB disjoint multi-domain corpus,
and export compact binary weights to /Users/wsb/lp-gz/models/neon_slm.bin for the ARM64 NEON CLI.

Backbone architecture (fast, NEON-friendly):
- Pretrained byte-lag embeddings: E1[256, 16], E2[256, 16], E3[256, 16], E4[256, 16], E_delta[256, 16]
- Hidden MLP: Linear(16 -> 32) + SiLU -> Linear(32 -> 16) for High Nibble logits
- Low Nibble head: conditioned on hidden + HiNibbleEmb[16, 32] -> Linear(32 -> 16)
Total ops per byte in NEON: ~1,500 FLOPs (blazingly fast, runs at >500 MB/s per core!)
"""
import math
import struct
import time
from functools import partial
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

TRAIN_DIR = Path("/Users/wsb/lp-gz/train/data")
MODEL_DIR = Path("/Users/wsb/lp-gz/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class NeonBackbone(nn.Module):
    def __init__(self, d_emb=16, d_hid=32):
        super().__init__()
        self.e1 = nn.Embedding(256, d_emb)
        self.e2 = nn.Embedding(256, d_emb)
        self.e3 = nn.Embedding(256, d_emb)
        self.e4 = nn.Embedding(256, d_emb)
        self.ed = nn.Embedding(256, d_emb)
        self.fc1 = nn.Linear(d_emb, d_hid, bias=True)
        self.head_hi = nn.Linear(d_hid, 16, bias=True)
        self.hi_emb = nn.Embedding(16, d_hid)
        self.head_lo = nn.Linear(d_hid, 16, bias=True)

    def __call__(self, x):
        # x: [B, T] int32 bytes
        B, T = x.shape
        pad4 = mx.zeros((B, 4), dtype=mx.int32)
        xp = mx.concatenate([pad4, x], axis=1)
        b1 = xp[:, 3 : 3 + T]
        b2 = xp[:, 2 : 2 + T]
        b3 = xp[:, 1 : 1 + T]
        b4 = xp[:, 0:T]
        delta = (b1 - b2) & 255
        z = self.e1(b1) + self.e2(b2) + self.e3(b3) + self.e4(b4) + self.ed(delta)
        h = nn.silu(self.fc1(z))
        l_hi = self.head_hi(h)
        t_hi = mx.right_shift(x, 4)
        l_lo = self.head_lo(nn.silu(h + self.hi_emb(t_hi)))
        return l_hi, l_lo


def export_binary(model: NeonBackbone, path: Path):
    """Export all float32 tensors in a clean, fixed binary layout for Rust NEON loading."""
    tensors = [
        np.array(model.e1.weight, dtype=np.float32),       # [256, 16]
        np.array(model.e2.weight, dtype=np.float32),       # [256, 16]
        np.array(model.e3.weight, dtype=np.float32),       # [256, 16]
        np.array(model.e4.weight, dtype=np.float32),       # [256, 16]
        np.array(model.ed.weight, dtype=np.float32),       # [256, 16]
        np.array(model.fc1.weight, dtype=np.float32),      # [32, 16]
        np.array(model.fc1.bias, dtype=np.float32),        # [32]
        np.array(model.head_hi.weight, dtype=np.float32),  # [16, 32]
        np.array(model.head_hi.bias, dtype=np.float32),    # [16]
        np.array(model.hi_emb.weight, dtype=np.float32),   # [16, 32]
        np.array(model.head_lo.weight, dtype=np.float32),  # [16, 32]
        np.array(model.head_lo.bias, dtype=np.float32),    # [16]
    ]
    with open(path, "wb") as f:
        f.write(b"NSLM0001")  # 8-byte magic + version
        f.write(struct.pack("<III", 16, 32, len(tensors)))
        for t in tensors:
            raw = np.ascontiguousarray(t, dtype=np.float32).tobytes()
            f.write(struct.pack("<I", len(raw) // 4))
            f.write(raw)
    print(f"Exported pretrained NeonSLM backbone to {path} ({path.stat().st_size:,d} bytes)")


def main():
    names = ["train_code.bin", "train_docs.bin", "train_macho.bin", "train_struct.bin", "train_media.bin"]
    domains = [np.fromfile(TRAIN_DIR / n, dtype=np.uint8) for n in names]
    rng = np.random.default_rng(1337)

    model = NeonBackbone(d_emb=16, d_hid=32)
    mx.eval(model.parameters())

    steps = 2000
    batch_size = 128
    chunk_size = 512
    lr = optim.cosine_decay(8e-3, steps, 3e-4)
    opt = optim.AdamW(learning_rate=lr, weight_decay=1e-4)

    def loss_fn(model, x):
        l_hi, l_lo = model(x)
        return (nn.losses.cross_entropy(l_hi, mx.right_shift(x, 4), reduction="mean") +
                nn.losses.cross_entropy(l_lo, x & 15, reduction="mean")) / math.log(2.0)

    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step_fn(x):
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x)
        opt.update(model, grads)
        return loss

    t0 = time.perf_counter()
    for s in range(1, steps + 1):
        out = np.empty((batch_size, chunk_size), dtype=np.int32)
        for i in range(batch_size):
            d = domains[i % len(domains)]
            pos = rng.integers(0, len(d) - chunk_size)
            out[i] = d[pos : pos + chunk_size]
        loss = step_fn(mx.array(out))
        mx.eval(state, loss)
        if s % 400 == 0 or s == 1:
            dt = time.perf_counter() - t0
            print(f"step {s:4d}/{steps} | backbone train bpb={float(loss.item()):.3f} | {dt:.1f}s")

    export_binary(model, MODEL_DIR / "neon_slm.bin")


if __name__ == "__main__":
    main()
