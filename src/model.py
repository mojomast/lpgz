"""NeonSLM: Hierarchical Patch-Byte Small Language Model for lossless neural compression."""
from dataclasses import dataclass, asdict
import mlx.core as mx
import mlx.nn as nn


@dataclass
class NeonSLMConfig:
    patch_size: int = 8        # P: bytes per global patch
    n_patches: int = 64        # N: patches per chunk (chunk_size = P * N = 512 bytes)
    d_model: int = 256         # Global Transformer hidden dim
    n_layers: int = 3          # Global Transformer layers
    n_heads: int = 8           # Attention heads
    d_ff: int = 512            # Global SwiGLU hidden dim
    d_byte_in: int = 32        # Byte embedding dim for patch input
    d_loc: int = 64            # Local byte decoder hidden dim

    @property
    def chunk_size(self) -> int:
        return self.patch_size * self.n_patches

    def to_dict(self):
        return asdict(self)


class GlobalBlock(nn.Module):
    def __init__(self, cfg: NeonSLMConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.d_model = cfg.d_model
        self.n1 = nn.RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = nn.RoPE(self.head_dim, traditional=False)
        self.n2 = nn.RMSNorm(cfg.d_model)
        self.w_gate_up = nn.Linear(cfg.d_model, 2 * cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def __call__(self, x, cache=None, use_cache=False):
        B, N, D = x.shape
        xn = self.n1(x)
        q, k, v = mx.split(self.qkv(xn), 3, axis=-1)
        q = q.reshape(B, N, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, N, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, N, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        if cache is not None:
            k_cache, v_cache, offset = cache
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)
            k = mx.concatenate([k_cache, k], axis=2)
            v = mx.concatenate([v_cache, v], axis=2)
            new_cache = (k, v, offset + N)
            scores = (q @ k.transpose(0, 1, 3, 2)) * (self.head_dim ** -0.5)
            weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(v.dtype)
            attn = weights @ v
        else:
            q = self.rope(q)
            k = self.rope(k)
            new_cache = (k, v, N) if use_cache else None
            scores = (q @ k.transpose(0, 1, 3, 2)) * (self.head_dim ** -0.5)
            if N > 1:
                idx = mx.arange(N)
                mask = idx[:, None] < idx[None, :]
                scores = mx.where(mask, mx.array(-1e9, dtype=scores.dtype), scores)
            weights = mx.softmax(scores.astype(mx.float32), axis=-1).astype(v.dtype)
            attn = weights @ v

        attn = attn.transpose(0, 2, 1, 3).reshape(B, N, D)
        x = x + self.proj(attn)

        u, v2 = mx.split(self.w_gate_up(self.n2(x)), 2, axis=-1)
        x = x + self.w_down(nn.silu(u) * v2)
        return x, new_cache


class NeonSLM(nn.Module):
    def __init__(self, cfg: NeonSLMConfig):
        super().__init__()
        self.cfg = cfg
        P = cfg.patch_size
        self.byte_emb = nn.Embedding(256, cfg.d_byte_in)
        self.patch_in = nn.Linear(P * cfg.d_byte_in, cfg.d_model, bias=False)
        self.bos_patch = mx.zeros((1, 1, cfg.d_model))

        self.blocks = [GlobalBlock(cfg) for _ in range(cfg.n_layers)]
        self.final_norm = nn.RMSNorm(cfg.d_model)
        self.to_local = nn.Linear(cfg.d_model, P * cfg.d_loc, bias=False)

        # Local autoregressive byte history (4 lags + 1st-order byte delta)
        self.emb_l1 = nn.Embedding(256, cfg.d_loc)
        self.emb_l2 = nn.Embedding(256, cfg.d_loc)
        self.emb_l3 = nn.Embedding(256, cfg.d_loc)
        self.emb_l4 = nn.Embedding(256, cfg.d_loc)
        self.emb_delta = nn.Embedding(256, cfg.d_loc)

        self.loc_norm = nn.RMSNorm(cfg.d_loc)
        self.loc_fc1 = nn.Linear(cfg.d_loc, cfg.d_loc * 2, bias=False)
        self.loc_fc2 = nn.Linear(cfg.d_loc, cfg.d_loc, bias=False)

        # Nibble-factorized exact byte output head (16 + 16 = 32 logits instead of 256)
        self.head_hi = nn.Linear(cfg.d_loc, 16, bias=True)
        self.hi_emb = nn.Embedding(16, cfg.d_loc)
        self.lo_fc = nn.Linear(cfg.d_loc, cfg.d_loc, bias=False)
        self.head_lo = nn.Linear(cfg.d_loc, 16, bias=True)

    def _local_from_features(self, g_loc, b1, b2, b3, b4):
        delta = (b1 - b2) & 255
        z = g_loc + self.emb_l1(b1) + self.emb_l2(b2) + self.emb_l3(b3) + self.emb_l4(b4) + self.emb_delta(delta)
        u, v = mx.split(self.loc_fc1(self.loc_norm(z)), 2, axis=-1)
        z = z + self.loc_fc2(nn.silu(u) * v)
        return z

    def forward_encode(self, x_bytes):
        """
        Parallel forward pass for training & compression.
        x_bytes: [B, T] int32 in [0, 255], where T = N * P.
        Returns: logits_hi [B, T, 16], logits_lo [B, T, 16]
        """
        B, T = x_bytes.shape
        P = self.cfg.patch_size
        N = T // P

        # Global patch input: shift right by 1 patch (BOS at patch 0, patches 0..N-2 for 1..N-1)
        patches = x_bytes.reshape(B, N, P)
        prev_patches = patches[:, :-1, :]  # [B, N-1, P]
        p_emb = self.byte_emb(prev_patches).reshape(B, N - 1, P * self.cfg.d_byte_in)
        p_vec = self.patch_in(p_emb)
        bos = mx.broadcast_to(self.bos_patch.astype(p_vec.dtype), (B, 1, self.cfg.d_model))
        h = mx.concatenate([bos, p_vec], axis=1)  # [B, N, d_model]

        for blk in self.blocks:
            h, _ = blk(h, cache=None)
        h = self.final_norm(h)
        g_loc = self.to_local(h).reshape(B, T, self.cfg.d_loc)

        # Build causal lags b_{t-1}, b_{t-2}, b_{t-3}, b_{t-4} (zero-padded at start of chunk)
        pad4 = mx.zeros((B, 4), dtype=mx.int32)
        xp = mx.concatenate([pad4, x_bytes], axis=1)  # [B, T+4]
        b1 = xp[:, 3:3 + T]
        b2 = xp[:, 2:2 + T]
        b3 = xp[:, 1:1 + T]
        b4 = xp[:, 0:T]

        z = self._local_from_features(g_loc, b1, b2, b3, b4)
        logits_hi = self.head_hi(z)
        target_hi = mx.right_shift(x_bytes, 4)
        z_lo = z + nn.silu(self.lo_fc(z + self.hi_emb(target_hi)))
        logits_lo = self.head_lo(z_lo)
        return logits_hi, logits_lo

    def global_step(self, prev_patch_bytes, caches):
        """
        Single global patch step for batched autoregressive decompression.
        prev_patch_bytes: None (for patch 0) or [B, P] int32
        caches: list of N_layers (k_cache, v_cache, offset) or None
        Returns: g_loc [B, P, d_loc], new_caches
        """
        P = self.cfg.patch_size
        if prev_patch_bytes is None:
            B = caches if isinstance(caches, int) else caches[0][0].shape[0]
            h = mx.broadcast_to(self.bos_patch.astype(self.byte_emb.weight.dtype), (B, 1, self.cfg.d_model))
            caches = [None] * len(self.blocks)
        else:
            B = prev_patch_bytes.shape[0]
            p_emb = self.byte_emb(prev_patch_bytes).reshape(B, 1, P * self.cfg.d_byte_in)
            h = self.patch_in(p_emb)

        new_caches = []
        for blk, c in zip(self.blocks, caches):
            h, nc = blk(h, cache=c, use_cache=True)
            new_caches.append(nc)
        h = self.final_norm(h)
        g_loc = self.to_local(h).reshape(B, P, self.cfg.d_loc)
        return g_loc, new_caches

    def local_step_hi(self, g_loc_j, b1, b2, b3, b4):
        """Predict high nibble logits [B, 16] and hidden z [B, d_loc] for byte j."""
        z = self._local_from_features(g_loc_j, b1, b2, b3, b4)
        return self.head_hi(z), z

    def local_step_lo(self, z, hi_nibble):
        """Predict low nibble logits [B, 16] given hidden z and decoded high nibble."""
        z_lo = z + nn.silu(self.lo_fc(z + self.hi_emb(hi_nibble)))
        return self.head_lo(z_lo)
