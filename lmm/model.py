"""A small decoder-only Transformer, written out rather than imported.

Why not just use HuggingFace GPT-2? Because at this size the model *is* the
project, and 200 lines you understand beat 20,000 you don't. Everything here is
standard and boring on purpose: pre-norm blocks, RMSNorm, RoPE, SwiGLU. Those
are the choices a 2024-era small LM makes, and each one is a small, well-
attested win over the GPT-2 original.

Default config is ~20M parameters. That number is not modesty:

  * 20M params against 50-200M training tokens is roughly compute-optimal for
    the corpus you can actually assemble. A bigger model overfits and trains
    slower, and buys you nothing.
  * 20M runs inference comfortably on CPU, which means the demo can be hosted
    for free. That single fact is worth more to this project than any quality
    gain from scaling up.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 1024
    n_layers: int = 6
    n_heads: int = 8
    d_model: int = 512
    d_ff: int = 2048
    max_seq_len: int = 1024
    dropout: float = 0.1
    rope_theta: float = 10_000.0
    tie_embeddings: bool = True   # saves ~1.5M params at this vocab size


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """LayerNorm without the mean-subtraction. Cheaper, and works as well."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


def build_rope_cache(seq_len: int, head_dim: int, theta: float, device, dtype):
    """Precompute the rotation angles for rotary position embeddings.

    RoPE encodes position by *rotating* each pair of channels in the query and
    key vectors by an angle proportional to the token's index. Attention then
    depends only on the difference of the two positions. For music this is a
    good fit: what makes a bar sound like a bar is its relation to the previous
    bar, not its absolute distance from the start of the file.
    """
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs).to(dtype), torch.sin(freqs).to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (batch, heads, seq, head_dim)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos = cos[None, None, : x.shape[2], :]
    sin = sin[None, None, : x.shape[2], :]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x, cos, sin, kv_cache=None):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        offset = 0 if kv_cache is None else kv_cache[0].shape[2]
        q = apply_rope(q, cos[offset : offset + T], sin[offset : offset + T])
        k = apply_rope(k, cos[offset : offset + T], sin[offset : offset + T])

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)
        new_cache = (k, v)

        # is_causal only makes sense when q and k have the same length; during
        # cached generation T == 1 and every cached key is legitimately visible.
        y = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=(kv_cache is None and T > 1),
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y), new_cache


class SwiGLU(nn.Module):
    """Gated feed-forward. Two projections in, one gate, one out."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ff = SwiGLU(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, kv_cache=None):
        # Pre-norm: normalise going *into* each sublayer, add the raw residual
        # back. Makes deep stacks trainable without a warmup-sensitive schedule.
        h, cache = self.attn(self.norm1(x), cos, sin, kv_cache)
        x = x + self.drop(h)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, cache


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------


class LMM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm_out = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.head.weight = self.embed.weight

        self._rope_device = None
        self.apply(self._init_weights)

        # Scale down the output projection of each residual branch by 1/sqrt(2L).
        # Without this the residual stream grows with depth and early training
        # is unstable.
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _rope(self, device, dtype):
        if self._rope_device != device:
            cos, sin = build_rope_cache(
                self.cfg.max_seq_len,
                self.cfg.d_model // self.cfg.n_heads,
                self.cfg.rope_theta,
                device,
                dtype,
            )
            self._cos, self._sin = cos, sin
            self._rope_device = device
        return self._cos, self._sin

    def forward(self, idx, targets=None, loss_mask=None, kv_caches=None):
        """idx: (B, T) int64.

        `loss_mask` is what ties this model to masking.py: we score only the
        tokens the model was actually asked to generate. Averaging loss over
        context tokens it was handed for free both wastes capacity and makes
        the training curve lie to you about how well infilling is going.
        """
        x = self.drop(self.embed(idx))
        cos, sin = self._rope(idx.device, x.dtype)

        new_caches = []
        for i, block in enumerate(self.blocks):
            cache = None if kv_caches is None else kv_caches[i]
            x, c = block(x, cos, sin, cache)
            new_caches.append(c)

        x = self.norm_out(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            flat_logits = logits[:, :-1].reshape(-1, logits.size(-1))
            flat_targets = targets[:, 1:].reshape(-1)
            per_token = F.cross_entropy(flat_logits, flat_targets, reduction="none")
            if loss_mask is not None:
                m = loss_mask[:, 1:].reshape(-1).float()
                loss = (per_token * m).sum() / m.sum().clamp(min=1.0)
            else:
                loss = per_token.mean()

        return logits, loss, new_caches

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.embed.weight.numel()
        return n


def build_model(vocab_size: int, **overrides) -> LMM:
    cfg = ModelConfig(vocab_size=vocab_size, **overrides)
    return LMM(cfg)
