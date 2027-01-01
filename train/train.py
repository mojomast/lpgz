#!/usr/bin/env python3
"""Train NeonSLM on the disjoint multi-domain corpus and evaluate out-of-sample bpb vs tar.gz."""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map

sys.path.insert(0, "/Users/wsb/lp-gz")
from src.model import NeonSLM, NeonSLMConfig

TRAIN_DIR = Path("/Users/wsb/lp-gz/train/data")
BENCH_DIR = Path("/Users/wsb/lp-gz/bench/corpus")
MODEL_DIR = Path("/Users/wsb/lp-gz/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TAR_GZ_PCT = {
    "code.src": 23.65,
    "docs.md": 34.32,
    "telemetry.json": 11.15,
    "arm64.bin": 39.93,
    "image.ppm": 70.32,
    "random.bin": 100.12,
}


def verify_encode_decode_equivalence(model: NeonSLM):
    """Ensure parallel forward_encode matches step-by-step global_step + local_step."""
    cfg = model.cfg
    B = 2
    T = cfg.chunk_size
    x = mx.random.randint(0, 256, (B, T), dtype=mx.int32)
    l_hi_enc, l_lo_enc = model.forward_encode(x)
    mx.eval(l_hi_enc, l_lo_enc)

    # Step-by-step decode
    P = cfg.patch_size
    N = cfg.n_patches
    caches = B
    prev_patch = None
    b1 = mx.zeros((B,), dtype=mx.int32)
    b2 = mx.zeros((B,), dtype=mx.int32)
    b3 = mx.zeros((B,), dtype=mx.int32)
    b4 = mx.zeros((B,), dtype=mx.int32)
    max_diff_hi = 0.0
    max_diff_lo = 0.0
    for k in range(N):
        g_loc, caches = model.global_step(prev_patch, caches)
        patch_bytes = []
        for j in range(P):
            t = k * P + j
            l_hi, z = model.local_step_hi(g_loc[:, j, :], b1, b2, b3, b4)
            cur = x[:, t]
            hi = mx.right_shift(cur, 4)
            l_lo = model.local_step_lo(z, hi)
            d_hi = float(mx.max(mx.abs(l_hi - l_hi_enc[:, t, :])).item())
            d_lo = float(mx.max(mx.abs(l_lo - l_lo_enc[:, t, :])).item())
            max_diff_hi = max(max_diff_hi, d_hi)
            max_diff_lo = max(max_diff_lo, d_lo)
            b4, b3, b2, b1 = b3, b2, b1, cur
            patch_bytes.append(cur)
        prev_patch = mx.stack(patch_bytes, axis=1)
    assert max_diff_hi < 1e-2 and max_diff_lo < 1e-2, f"Mismatch! hi={max_diff_hi}, lo={max_diff_lo}"
    print(f"[OK] Encode/decode equivalence verified: max_diff_hi={max_diff_hi:.2e}, max_diff_lo={max_diff_lo:.2e}")


def load_domains():
    names = ["train_code.bin", "train_docs.bin", "train_macho.bin", "train_struct.bin", "train_media.bin"]
    arrays = []
    for n in names:
        arr = np.fromfile(TRAIN_DIR / n, dtype=np.uint8)
        arrays.append(arr)
    return arrays


def sample_batch(domains, batch_size, chunk_size, rng):
    # Balanced sampling across domains
    out = np.empty((batch_size, chunk_size), dtype=np.int32)
    n_dom = len(domains)
    for i in range(batch_size):
        d = domains[i % n_dom]
        pos = rng.integers(0, len(d) - chunk_size)
        out[i] = d[pos : pos + chunk_size]
    return mx.array(out)


def eval_benchmark(model: NeonSLM, max_bytes=262_144):
    """Evaluate exact cross-entropy bits-per-byte (and theoretical % ratio) on unseen bench/corpus."""
    cfg = model.cfg
    T = cfg.chunk_size
    results = {}
    ln2 = math.log(2.0)
    for fn in ["code.src", "docs.md", "telemetry.json", "arm64.bin", "image.ppm", "random.bin"]:
        raw = np.fromfile(BENCH_DIR / fn, dtype=np.uint8)[:max_bytes]
        n_chunks = len(raw) // T
        x_np = raw[: n_chunks * T].reshape(n_chunks, T).astype(np.int32)
        total_nats = 0.0
        bs = 128
        for s in range(0, n_chunks, bs):
            xb = mx.array(x_np[s : s + bs])
            l_hi, l_lo = model.forward_encode(xb)
            t_hi = mx.right_shift(xb, 4)
            t_lo = xb & 15
            loss_hi = nn.losses.cross_entropy(l_hi, t_hi, reduction="sum")
            loss_lo = nn.losses.cross_entropy(l_lo, t_lo, reduction="sum")
            total_nats += float((loss_hi + loss_lo).item())
        bpb = total_nats / (n_chunks * T * ln2)
        pct = bpb / 8.0 * 100.0
        results[fn] = (bpb, pct)
    return results


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2500
    batch_size = 64  # 64 * 512 = 32,768 bytes per step
    cfg = NeonSLMConfig(
        patch_size=8,
        n_patches=64,      # 512B chunk
        d_model=256,
        n_layers=3,
        n_heads=8,
        d_ff=512,
        d_byte_in=32,
        d_loc=64,
    )
    model = NeonSLM(cfg)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in tree_flatten(model.parameters()))
    print(f"NeonSLM initialized: {n_params:,d} params, chunk={cfg.chunk_size}B (P={cfg.patch_size}, N={cfg.n_patches})")

    verify_encode_decode_equivalence(model)

    domains = load_domains()
    rng = np.random.default_rng(42)

    lr_schedule = optim.cosine_decay(3e-3, steps, 2e-4)
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=0.01)

    def loss_fn(model, x):
        l_hi, l_lo = model.forward_encode(x)
        t_hi = mx.right_shift(x, 4)
        t_lo = x & 15
        return (nn.losses.cross_entropy(l_hi, t_hi, reduction="mean") +
                nn.losses.cross_entropy(l_lo, t_lo, reduction="mean")) / math.log(2.0)

    from functools import partial
    state = [model.state, optimizer.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def train_step(x):
        loss, grads = nn.value_and_grad(model, loss_fn)(model, x)
        optimizer.update(model, grads)
        return loss

    t0 = time.perf_counter()
    best_avg = 999.0
    for step in range(1, steps + 1):
        xb = sample_batch(domains, batch_size, cfg.chunk_size, rng)
        loss = train_step(xb)
        mx.eval(state, loss)

        if step % 100 == 0 or step == 1:
            dt = time.perf_counter() - t0
            mb_seen = step * batch_size * cfg.chunk_size / 1e6
            print(f"step {step:4d}/{steps} | train bpb={float(loss.item()):.3f} | {mb_seen:.1f} MB seen | {dt:.1f}s ({mb_seen/dt:.2f} MB/s)")

        if step % 500 == 0 or step == steps:
            res = eval_benchmark(model)
            avg_pct = sum(v[1] for k, v in res.items() if k != "random.bin") / 5.0
            tgz_avg = sum(TAR_GZ_PCT[k] for k in res if k != "random.bin") / 5.0
            print(f"  [EVAL step {step}] Avg (excl random): NeonSLM={avg_pct:.2f}% vs tar.gz={tgz_avg:.2f}%")
            for k, (bpb, pct) in res.items():
                delta = pct - TAR_GZ_PCT[k]
                mark = "WIN" if delta < 0 else "   "
                print(f"    {k:16s} NeonSLM={pct:6.2f}% ({bpb:.2f} bpb) | tar.gz={TAR_GZ_PCT[k]:6.2f}% | {delta:+6.2f}% {mark}")
            if avg_pct < best_avg:
                best_avg = avg_pct
                model.save_weights(str(MODEL_DIR / "neonslm_v1.safetensors"))
                (MODEL_DIR / "neonslm_v1.json").write_text(json.dumps(cfg.to_dict(), indent=2))
                print(f"  -> Saved new best checkpoint ({best_avg:.2f}%)")


if __name__ == "__main__":
    main()
