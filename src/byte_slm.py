"""ByteNeonSLM: True byte-level Small Language Model with RoPE Causal Attention (induction heads!) + Nibble Head."""
from dataclasses import dataclass, asdict
import mlx.core as mx
import mlx.nn as nn


@dataclass
class ByteSLMConfig:
    chunk_size: int = 256      # Context window in bytes (every byte attends to all previous bytes!)
    d_model: int = 192
    n_layers: int = 4
    n_heads: int = 6
    d_ff: int = 384

    def to_dict(self):
        return asdict(self)


class ByteBlock(nn.Module):
    def __init__(self, cfg: ByteSLMConfig):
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
        B, T, D = x.shape
        xn = self.n1(x)
        q, k, v = mx.split(self.qkv(xn), 3, axis=-1)
        q = q.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        if cache is not None:
            k_cache, v_cache, offset = cache
            q = self.rope(q, offset=offset)
            k = self.rope(k, offset=offset)
            k = mx.concatenate([k_cache, k], axis=2)
            v = mx.concatenate([v_cache, v], axis=2)
            new_cache = (k, v, offset + T)
            attn = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.head_dim ** -0.5, mask=None if T == 1 else "causal"
            )
        else:
            q = self.rope(q)
            k = self.rope(k)
            new_cache = (k, v, T) if use_cache else None
            attn = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.head_dim ** -0.5, mask="causal" if T > 1 else None
            )

        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, D)
        x = x + self.proj(attn)
        u, v2 = mx.split(self.w_gate_up(self.n2(x)), 2, axis=-1)
        x = x + self.w_down(nn.silu(u) * v2)
        return x, new_cache


class ByteNeonSLM(nn.Module):
    def __init__(self, cfg: ByteSLMConfig):
        super().__init__()
        self.cfg = cfg
        # 256 byte tokens + 1 BOS token (id = 256)
        self.emb = nn.Embedding(257, cfg.d_model)
        self.blocks = [ByteBlock(cfg) for _ in range(cfg.n_layers)]
        self.final_norm = nn.RMSNorm(cfg.d_model)
        # Direct 256-way byte head (or nibble head — let's use direct 256-way first for max quality!)
        self.head = nn.Linear(cfg.d_model, 256, bias=True)

    def forward_encode(self, x_bytes):
        """
        x_bytes: [B, T] int32 in [0, 255].
        Shifts right with BOS=256 to predict x_bytes[0..T-1].
        Returns logits [B, T, 256].
        """
        B, T = x_bytes.shape
        bos = mx.full((B, 1), 256, dtype=mx.int32)
        inp = mx.concatenate([bos, x_bytes[:, :-1]], axis=1)
        h = self.emb(inp)
        for blk in self.blocks:
            h, _ = blk(h)
        return self.head(self.final_norm(h))
