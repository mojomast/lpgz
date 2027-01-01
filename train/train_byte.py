#!/usr/bin/env python3
"""Train ByteNeonSLM (true byte-level RoPE Transformer with induction heads) and evaluate out-of-sample bpb."""
import json
import math
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

sys.path.insert(0, "/Users/wsb/lp-gz")
from src.byte_slm import ByteNeonSLM, ByteSLMConfig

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


def load_domains():
    names = ["train_code.bin", "train_docs.bin", "train_macho.bin", "train_struct.bin", "train_media.bin"]
    return [np.fromfile(TRAIN_DIR / n, dtype=np.uint8) for n in names]


def sample_batch(domains, batch_size, chunk_size, rng):
    out = np.empty((batch_size, chunk_size), dtype=np.int32)
    n_dom = len(domains)
    for i in range(batch_size):
        d = domains[i % n_dom]
        pos = rng.integers(0, len(d) - chunk_size)
        out[i] = d[pos : pos + chunk_size]
    return mx.array(out)


def eval_benchmark(model: ByteNeonSLM, max_bytes=131_072):
    T = model.cfg.chunk_size
    results = {}
    ln2 = math.log(2.0)
    for fn in ["code.src", "docs.md", "telemetry.json", "arm64.bin", "image.ppm", "random.bin"]:
        raw = np.fromfile(BENCH_DIR / fn, dtype=np.uint8)[:max_bytes]
        n_chunks = len(raw) // T
        x_np = raw[: n_chunks * T].reshape(n_chunks, T).astype(np.int32)
        total_nats = 0.0
        bs = 64
        for s in range(0, n_chunks, bs):
            xb = mx.array(x_np[s : s + bs])
            logits = model.forward_encode(xb)
            total_nats += float(nn.losses.cross_entropy(logits, xb, reduction="sum").item())
        bpb = total_nats / (n_chunks * T * ln2)
        pct = bpb / 8.0 * 100.0
        results[fn] = (bpb, pct)
    return results


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    batch_size = 64  # 64 * 512 = 32,768 bytes/step
    cfg = ByteSLMConfig(chunk_size=512, d_model=192, n_layers=4, n_heads=6, d_ff=384)
    model = ByteNeonSLM(cfg)
    mx.eval(model.parameters())
    n_params = sum(p.size for _, p in tree_flatten(model.parameters()))
    print(f"ByteNeonSLM initialized: {n_params:,d} params, ctx={cfg.chunk_size}B")

    domains = load_domains()
    rng = np.random.default_rng(42)

    lr_schedule = optim.cosine_decay(3e-3, steps, 1e-4)
    optimizer = optim.AdamW(learning_rate=lr_schedule, weight_decay=0.01)

    def loss_fn(model, x):
        logits = model.forward_encode(x)
        return nn.losses.cross_entropy(logits, x, reduction="mean") / math.log(2.0)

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

        if step % 200 == 0 or step == 1:
            dt = time.perf_counter() - t0
            mb_seen = step * batch_size * cfg.chunk_size / 1e6
            print(f"step {step:4d}/{steps} | train bpb={float(loss.item()):.3f} | {mb_seen:.1f} MB | {dt:.1f}s")

        if step % 500 == 0 or step == steps:
            res = eval_benchmark(model)
            avg_pct = sum(v[1] for k, v in res.items() if k != "random.bin") / 5.0
            tgz_avg = sum(TAR_GZ_PCT[k] for k in res if k != "random.bin") / 5.0
            print(f"  [EVAL step {step}] Avg (excl random): ByteNeonSLM={avg_pct:.2f}% vs tar.gz={tgz_avg:.2f}%")
            for k, (bpb, pct) in res.items():
                delta = pct - TAR_GZ_PCT[k]
                mark = "WIN" if delta < 0 else "   "
                print(f"    {k:16s} ByteSLM={pct:6.2f}% ({bpb:.2f} bpb) | tar.gz={TAR_GZ_PCT[k]:6.2f}% | {delta:+6.2f}% {mark}")
            if avg_pct < best_avg:
                best_avg = avg_pct
                model.save_weights(str(MODEL_DIR / "byteslm_v1.safetensors"))
                (MODEL_DIR / "byteslm_v1.json").write_text(json.dumps(cfg.to_dict(), indent=2))
                print(f"  -> Saved new best checkpoint ({best_avg:.2f}%)")


if __name__ == "__main__":
    main()
