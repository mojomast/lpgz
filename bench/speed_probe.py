#!/usr/bin/env python3
"""Benchmark actual Apple M6 GPU throughput (MB/s) for tiny neural SLM architectures."""
import time
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map, tree_flatten


class FastByteSLM(nn.Module):
    """Lightweight causal depthwise-conv + gated-MLP + nibble-head SLM."""
    def __init__(self, d=96, n_layers=3, kernel_size=5):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(256, d)
        self.convs = [nn.Conv1d(d, d, kernel_size=kernel_size, groups=d) for _ in range(n_layers)]
        self.fc1 = [nn.Linear(d, d * 2, bias=False) for _ in range(n_layers)]
        self.fc2 = [nn.Linear(d, d, bias=False) for _ in range(n_layers)]
        self.norms = [nn.RMSNorm(d) for _ in range(n_layers)]
        self.final_norm = nn.RMSNorm(d)
        self.head_hi = nn.Linear(d, 16, bias=True)
        self.hi_emb = nn.Embedding(16, d)
        self.head_lo = nn.Linear(d, 16, bias=True)
        self.kernel_size = kernel_size

    def __call__(self, x_prev, target_hi):
        # x_prev: [B, T] int32 (previous bytes, shifted by 1)
        # target_hi: [B, T] int32 (high nibble of current byte, for teacher-forced encoding)
        h = self.emb(x_prev).astype(mx.float16)
        for conv, f1, f2, norm in zip(self.convs, self.fc1, self.fc2, self.norms):
            r = h
            x = norm(h)
            # Causal left pad
            x_pad = mx.pad(x, [(0, 0), (self.kernel_size - 1, 0), (0, 0)])
            x = conv(x_pad)
            u, v = mx.split(f1(x), 2, axis=-1)
            h = r + f2(nn.silu(u) * v)
        h = self.final_norm(h)
        logits_hi = self.head_hi(h)
        logits_lo = self.head_lo(h + self.hi_emb(target_hi).astype(mx.float16))
        return logits_hi, logits_lo


def main():
    for d, n_layers in [(64, 2), (96, 3), (128, 3), (128, 4)]:
        model = FastByteSLM(d=d, n_layers=n_layers, kernel_size=7)
        model.update(tree_map(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x, model.parameters()))
        mx.eval(model.parameters())

        # Count params
        n_params = sum(p.size for _, p in tree_flatten(model.parameters()))

        B, T = 256, 1024  # 262,144 bytes per batch
        x_prev = mx.random.randint(0, 256, (B, T))
        t_hi = mx.random.randint(0, 16, (B, T))
        mx.eval(x_prev, t_hi)

        compiled_fn = mx.compile(lambda a, b: model(a, b))
        # Warmup
        for _ in range(3):
            out = compiled_fn(x_prev, t_hi)
            mx.eval(out)

        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            out = compiled_fn(x_prev, t_hi)
            mx.eval(out)
        dt = time.perf_counter() - t0
        mb_s = (iters * B * T) / dt / 1e6
        print(f"FastByteSLM(d={d:3d}, L={n_layers}) params={n_params:>7,d} -> ENCODE throughput: {mb_s:6.1f} MB/s")


if __name__ == "__main__":
    main()
