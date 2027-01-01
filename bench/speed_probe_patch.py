#!/usr/bin/env python3
"""Benchmark patch-level (P=4, P=8) neural SLM architectures on Apple M6 GPU."""
import time
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_map, tree_flatten


class PatchTransformerSLM(nn.Module):
    """MegaByte-style Patch Transformer SLM: operates on P-byte patches, predicts all P bytes via local gated head."""
    def __init__(self, P=8, d=192, n_layers=2, n_heads=6):
        super().__init__()
        self.P = P
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        # Embed each of the P bytes in a patch and project to d
        self.byte_emb = nn.Embedding(256, 32)
        self.patch_in = nn.Linear(P * 32, d, bias=False)
        self.qkv = [nn.Linear(d, 3 * d, bias=False) for _ in range(n_layers)]
        self.proj = [nn.Linear(d, d, bias=False) for _ in range(n_layers)]
        self.ff1 = [nn.Linear(d, d * 2, bias=False) for _ in range(n_layers)]
        self.ff2 = [nn.Linear(d, d, bias=False) for _ in range(n_layers)]
        self.n1 = [nn.RMSNorm(d) for _ in range(n_layers)]
        self.n2 = [nn.RMSNorm(d) for _ in range(n_layers)]
        self.final_norm = nn.RMSNorm(d)
        # Predict P * 16 high-nibble logits and P * 16 low-nibble logits from patch state + local prev bytes
        self.to_local = nn.Linear(d, P * 64, bias=False)
        self.local_byte_emb = nn.Embedding(256, 64)
        self.local_hi_emb = nn.Embedding(16, 64)
        self.head_hi = nn.Linear(64, 16, bias=True)
        self.head_lo = nn.Linear(64, 16, bias=True)

    def __call__(self, patches_prev, cur_bytes_prev, target_hi):
        # patches_prev: [B, N, P] int32
        # cur_bytes_prev: [B, N, P] int32 (within-patch shifted previous byte)
        # target_hi: [B, N, P] int32
        B, N, P = patches_prev.shape
        x = self.byte_emb(patches_prev).astype(mx.float16).reshape(B, N, P * 32)
        h = self.patch_in(x)  # [B, N, d]

        for qkv, proj, ff1, ff2, n1, n2 in zip(self.qkv, self.proj, self.ff1, self.ff2, self.n1, self.n2):
            xn = n1(h)
            q, k, v = mx.split(qkv(xn), 3, axis=-1)
            q = q.reshape(B, N, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = k.reshape(B, N, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = v.reshape(B, N, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5, mask="causal")
            attn = attn.transpose(0, 2, 1, 3).reshape(B, N, self.d)
            h = h + proj(attn)
            u, v2 = mx.split(ff1(n2(h)), 2, axis=-1)
            h = h + ff2(nn.silu(u) * v2)

        h = self.final_norm(h)
        loc = self.to_local(h).reshape(B, N, P, 64) + self.local_byte_emb(cur_bytes_prev).astype(mx.float16)
        logits_hi = self.head_hi(loc)
        logits_lo = self.head_lo(loc + self.local_hi_emb(target_hi).astype(mx.float16))
        return logits_hi, logits_lo


def main():
    for P, d, L, heads, N in [
        (4, 128, 2, 4, 128),
        (8, 192, 2, 6, 128),
        (8, 256, 3, 8, 128),
        (16, 256, 3, 8, 64),
    ]:
        model = PatchTransformerSLM(P=P, d=d, n_layers=L, n_heads=heads)
        model.update(tree_map(lambda x: x.astype(mx.float16) if x.dtype == mx.float32 else x, model.parameters()))
        mx.eval(model.parameters())
        n_params = sum(p.size for _, p in tree_flatten(model.parameters()))

        B = 256  # B * N * P bytes per batch
        n_bytes = B * N * P
        p_prev = mx.random.randint(0, 256, (B, N, P))
        c_prev = mx.random.randint(0, 256, (B, N, P))
        t_hi = mx.random.randint(0, 16, (B, N, P))
        mx.eval(p_prev, c_prev, t_hi)

        fn = mx.compile(lambda a, b, c: model(a, b, c))
        for _ in range(3):
            out = fn(p_prev, c_prev, t_hi)
            mx.eval(out)

        iters = 30
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn(p_prev, c_prev, t_hi)
            mx.eval(out)
        dt = time.perf_counter() - t0
        mb_s = (iters * n_bytes) / dt / 1e6
        print(f"PatchSLM(P={P:2d}, d={d:3d}, L={L}, ctx={N*P:4d}B) params={n_params:>8,d} -> {mb_s:6.1f} MB/s")


if __name__ == "__main__":
    main()
