#!/usr/bin/env python3
"""Test Causal Superblock Test-Time Training (TTT) on NeonSLM v1 across ALL unseen benchmark files!"""
import math
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

sys.path.insert(0, "/Users/wsb/lp-gz")
from src.model import NeonSLM, NeonSLMConfig

BENCH_DIR = Path("/Users/wsb/lp-gz/bench/corpus")
TAR_GZ_PCT = {
    "code.src": 23.65,
    "docs.md": 34.32,
    "telemetry.json": 11.15,
    "arm64.bin": 39.93,
    "image.ppm": 70.32,
    "random.bin": 100.12,
}


def eval_with_ttt(fn, sb_chunks=64, ttt_steps=3, lr=4e-3):
    """
    Strictly causal superblock evaluation:
    - Predict superblock m using weights adapted ONLY on superblocks 0..m-1!
    - Then run ttt_steps gradient updates on superblock m.
    """
    cfg = NeonSLMConfig()
    model = NeonSLM(cfg)
    model.load_weights("/Users/wsb/lp-gz/models/neonslm_v1.safetensors")
    mx.eval(model.parameters())

    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.0)
    state = [model.state, optimizer.state]

    def loss_fn(model, x):
        l_hi, l_lo = model.forward_encode(x)
        t_hi = mx.right_shift(x, 4)
        t_lo = x & 15
        return (nn.losses.cross_entropy(l_hi, t_hi, reduction="mean") +
                nn.losses.cross_entropy(l_lo, t_lo, reduction="mean"))

    @partial(mx.compile, inputs=state, outputs=state)
    def ttt_step(x):
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x)
        optimizer.update(model, grads)
        return loss

    @mx.compile
    def eval_loss(x):
        l_hi, l_lo = model.forward_encode(x)
        t_hi = mx.right_shift(x, 4)
        t_lo = x & 15
        return (nn.losses.cross_entropy(l_hi, t_hi, reduction="sum") +
                nn.losses.cross_entropy(l_lo, t_lo, reduction="sum"))

    raw = np.fromfile(BENCH_DIR / fn, dtype=np.uint8)
    T = cfg.chunk_size
    n_chunks = len(raw) // T
    x_all = raw[: n_chunks * T].reshape(n_chunks, T).astype(np.int32)

    total_nats = 0.0
    total_bytes = n_chunks * T
    t0 = time.perf_counter()
    for s in range(0, n_chunks, sb_chunks):
        xb = mx.array(x_all[s : s + sb_chunks])
        # 1. Strictly causal: measure compression BEFORE adapting on xb
        nats = eval_loss(xb)
        mx.eval(nats)
        total_nats += float(nats.item())
        # 2. Adapt on xb for future superblocks
        for _ in range(ttt_steps):
            l = ttt_step(xb)
            mx.eval(state, l)

    dt = time.perf_counter() - t0
    bpb = total_nats / (total_bytes * math.log(2.0))
    pct = bpb / 8.0 * 100.0
    mb_s = total_bytes / dt / 1e6
    return bpb, pct, mb_s


def main():
    print(f"{'File':16s} | {'NeonSLM+TTT':>11s} {'bpb':>6s} | {'tar.gz':>7s} | {'Delta':>7s} | {'Speed':>8s}")
    print("-" * 72)
    pcts = []
    tgzs = []
    for fn in ["code.src", "docs.md", "telemetry.json", "arm64.bin", "image.ppm", "random.bin"]:
        bpb, pct, mb_s = eval_with_ttt(fn, sb_chunks=64, ttt_steps=3, lr=4e-3)
        tgz = TAR_GZ_PCT[fn]
        delta = pct - tgz
        mark = "WIN" if delta < 0 else "   "
        print(f"{fn:16s} | {pct:10.2f}% {bpb:6.2f} | {tgz:6.2f}% | {delta:+6.2f}% {mark} | {mb_s:6.1f} MB/s")
        if fn != "random.bin":
            pcts.append(pct)
            tgzs.append(tgz)
    print("-" * 72)
    print(f"{'AVG (non-rand)':16s} | {sum(pcts)/len(pcts):10.2f}%        | {sum(tgzs)/len(tgzs):6.2f}% | {sum(pcts)/len(pcts)-sum(tgzs)/len(tgzs):+6.2f}%")


if __name__ == "__main__":
    main()
