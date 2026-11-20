"""Moderne Transformer-Bausteine: RMSNorm, RoPE, GQA (SDPA), QK-Norm und SwiGLU."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from tlv_ai.model.config import ModelConfig

if TYPE_CHECKING:
    from tlv_ai.inference.kv_cache import KVCache


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (numerisch stabil in FP32)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(orig_dtype) * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE) mit dynamisch erweiterbarem Cache."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get_cos_sin(
        self, start_pos: int, seq_len: int, device: torch.device, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        needed = start_pos + seq_len
        if needed > self.cos_cached.size(0) or self.cos_cached.device != device:
            new_len = max(needed, self.cos_cached.size(0))
            self._build_cache(new_len, device=device)
        cos = self.cos_cached[start_pos : start_pos + seq_len].to(dtype=dtype)
        sin = self.sin_cached[start_pos : start_pos + seq_len].to(dtype=dtype)
        # Form: (1, 1, T, head_dim)
        return cos[None, None, :, :], sin[None, None, :, :]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    """Grouped-Query Attention (GQA) mit optionaler QK-Norm, RoPE, KV-Cache & Flash/SDPA."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.kv_groups = config.kv_groups
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps) if config.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        *,
        start_pos: int = 0,
        kv_cache: "KVCache | None" = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        cos, sin = rope.get_cos_sin(start_pos, seq_len, device=x.device, dtype=q.dtype)
        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_idx, k, v)

        if self.kv_groups > 1:
            k_attn = k.repeat_interleave(self.kv_groups, dim=1)
            v_attn = v.repeat_interleave(self.kv_groups, dim=1)
        else:
            k_attn, v_attn = k, v

        kv_len = k_attn.size(2)
        drop_p = self.dropout if self.training else 0.0

        if seq_len == kv_len and seq_len > 1:
            # Schneller SDPA/FlashAttention-Pfad für Training & Prompt-Prefill
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, dropout_p=drop_p, is_causal=True
            )
        elif seq_len == 1:
            # Ein-Token-Dekodierung mit KV-Cache: sieht alle bisher gecachten Keys
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=None, dropout_p=0.0, is_causal=False
            )
        else:
            # Chunked-Dekodierung mit vorhandenem KV-Cache: explizite kausale Maske
            q_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device)[:, None]
            k_pos = torch.arange(kv_len, device=x.device)[None, :]
            causal_mask = k_pos <= q_pos
            attn_out = F.scaled_dot_product_attention(
                q, k_attn, v_attn, attn_mask=causal_mask, dropout_p=drop_p, is_causal=False
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(attn_out)


class SwiGLUFFN(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class TransformerBlock(nn.Module):
    """Pre-Norm Decoder-Block mit optionalem Gradient-Checkpointing."""

    def __init__(self, config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config, layer_idx)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLUFFN(config)
        self.gradient_checkpointing: bool = False

    def _forward_impl(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        start_pos: int,
        kv_cache: "KVCache | None",
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), rope, start_pos=start_pos, kv_cache=kv_cache)
        x = x + self.ffn(self.ffn_norm(x))
        return x

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        *,
        start_pos: int = 0,
        kv_cache: "KVCache | None" = None,
    ) -> torch.Tensor:
        if self.gradient_checkpointing and self.training and kv_cache is None:
            return checkpoint(
                lambda inp: self._forward_impl(inp, rope, start_pos, None),
                x,
                use_reentrant=False,
            )
        return self._forward_impl(x, rope, start_pos, kv_cache)
