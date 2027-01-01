"""Llama / Qwen2-family decoder-only transformer.

Module names mirror Hugging Face checkpoints (``model.layers.0.self_attn.q_proj``
and so on) so weights load by name with no remapping table.

Two forward paths share all weights:

* :meth:`Transformer.forward` takes padded ``[B, T]`` batches with no cache.
  Used for training and for scoring logprobs.
* :meth:`Transformer.forward_paged` takes flattened ragged tokens plus a paged
  KV cache. Used by the inference engine for prefill and decode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from zengine import kernels
from zengine.config import ModelConfig
from zengine.distributed.parallel import (
    ColumnParallelLinear,
    RowParallelLinear,
    VocabParallelEmbedding,
    tp_size,
)


@dataclass
class AttentionMetadata:
    """Describes one ragged engine step.

    slot_mapping: ``[N]`` flat cache slot for every new token.
    block_tables: ``[B, max_blocks]`` int32 physical block ids per sequence.
    context_lens: total cached length per sequence *after* this step.
    query_lens: number of new tokens per sequence in this step.
    """

    slot_mapping: torch.Tensor
    block_tables: torch.Tensor
    context_lens: list[int]
    query_lens: list[int]


# ----------------------------------------------------------------------- RoPE
def rope_inv_freq(head_dim: int, theta: float, scaling: dict | None) -> torch.Tensor:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64, device="cpu") / head_dim))
    rope_type = (scaling or {}).get("rope_type", (scaling or {}).get("type"))
    if rope_type == "llama3":
        factor = scaling["factor"]
        low, high = scaling.get("low_freq_factor", 1.0), scaling.get("high_freq_factor", 4.0)
        orig = scaling["original_max_position_embeddings"]
        wavelen = 2 * math.pi / inv
        inv_l = torch.where(wavelen > orig / low, inv / factor, inv)
        smooth = (orig / wavelen - low) / (high - low)
        smoothed = (1 - smooth) * inv_l / factor + smooth * inv_l
        medium = (wavelen >= orig / high) & (wavelen <= orig / low)
        inv = torch.where(medium, smoothed, inv_l)
    elif rope_type == "linear":
        inv = inv / scaling["factor"]
    elif rope_type not in (None, "default"):
        raise NotImplementedError(f"rope_scaling type {rope_type!r}")
    return inv.float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE (HF convention). ``cos``/``sin`` broadcast against
    ``x[..., :D/2]``."""
    x1, x2 = x.chunk(2, dim=-1)
    xf1, xf2 = x1.float(), x2.float()
    return torch.cat((xf1 * cos - xf2 * sin, xf2 * cos + xf1 * sin), dim=-1).to(x.dtype)


# ---------------------------------------------------------------------- blocks
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return kernels.rms_norm(x, self.weight, self.eps)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        tp = tp_size()
        hd = cfg.head_dim
        if cfg.n_kv_heads % tp:
            raise ValueError("n_kv_heads must be divisible by tensor-parallel size")
        self.n_heads = cfg.n_heads // tp
        self.n_kv = cfg.n_kv_heads // tp
        self.head_dim = hd
        self.scale = hd**-0.5
        self.q_proj = ColumnParallelLinear(cfg.dim, cfg.n_heads * hd, bias=cfg.attention_bias)
        self.k_proj = ColumnParallelLinear(cfg.dim, cfg.n_kv_heads * hd, bias=cfg.attention_bias)
        self.v_proj = ColumnParallelLinear(cfg.dim, cfg.n_kv_heads * hd, bias=cfg.attention_bias)
        self.o_proj = RowParallelLinear(cfg.n_heads * hd, cfg.dim)

    def _qkv(self, x, cos, sin):
        lead = x.shape[:-1]
        q = self.q_proj(x).view(*lead, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(*lead, self.n_kv, self.head_dim)
        v = self.v_proj(x).view(*lead, self.n_kv, self.head_dim)
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def forward(self, x, cos, sin, attn_mask: torch.Tensor | None = None):
        """Dense causal path. x: ``[B, T, dim]``."""
        b, t, _ = x.shape
        q, k, v = self._qkv(x, cos, sin)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))  # [B, H, T, D]
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        if attn_mask is None:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
        else:
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        return self.o_proj(o.transpose(1, 2).reshape(b, t, -1))

    def forward_paged(self, x, cos, sin, meta: AttentionMetadata, kv_cache):
        """Ragged paged path. x: ``[N, dim]``."""
        q, k, v = self._qkv(x, cos, sin)
        k_cache, v_cache = kv_cache
        kernels.store_kv(k_cache, v_cache, k, v, meta.slot_mapping)
        o = kernels.paged_attention(
            q, k_cache, v_cache, meta.block_tables, meta.context_lens, meta.query_lens, self.scale
        )
        return self.o_proj(o.reshape(x.shape[0], -1))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = ColumnParallelLinear(cfg.dim, cfg.ffn_dim)
        self.up_proj = ColumnParallelLinear(cfg.dim, cfg.ffn_dim)
        self.down_proj = RowParallelLinear(cfg.ffn_dim, cfg.dim)

    def forward(self, x):
        return self.down_proj(kernels.swiglu(self.gate_proj(x), self.up_proj(x)))


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.self_attn = Attention(cfg)
        self.mlp = MLP(cfg)
        self.input_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.post_attention_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)

    def forward(self, x, cos, sin, attn_mask=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, attn_mask)
        return x + self.mlp(self.post_attention_layernorm(x))

    def forward_paged(self, x, cos, sin, meta, kv_cache):
        x = x + self.self_attn.forward_paged(self.input_layernorm(x), cos, sin, meta, kv_cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class _Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = _Backbone(cfg)
        self.lm_head = ColumnParallelLinear(cfg.dim, cfg.vocab_size, gather_output=True)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        # Kept out of the module's buffers so .to(bfloat16) and meta-device
        # init can never degrade it; moved to the right device lazily.
        self._inv_freq = rope_inv_freq(cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)
        # Recompute each layer's activations in backward instead of storing them.
        self.gradient_checkpointing = False

    def _cos_sin(self, positions: torch.Tensor):
        if self._inv_freq.device != positions.device:
            self._inv_freq = self._inv_freq.to(positions.device)
        freqs = positions.float().unsqueeze(-1) * self._inv_freq  # [..., D/2]
        return freqs.cos().unsqueeze(-2), freqs.sin().unsqueeze(-2)  # broadcast over heads

    # ------------------------------------------------------------ dense path
    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``[B, T]`` token ids -> ``[B, T, dim]`` final normed hidden states."""
        if positions is None:
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        cos, sin = self._cos_sin(positions)
        h = self.model.embed_tokens(input_ids)
        ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()
        for layer in self.model.layers:
            h = checkpoint(layer, h, cos, sin, attn_mask, use_reentrant=False) if ckpt else layer(h, cos, sin, attn_mask)
        return self.model.norm(h)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``[B, T]`` token ids -> ``[B, T, vocab]`` logits. Right-padding is
        safe under the causal mask; pass ``attn_mask`` for anything else."""
        return self.lm_head(self.forward_hidden(input_ids, positions, attn_mask))

    # ------------------------------------------------------------ paged path
    def forward_paged(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        meta: AttentionMetadata,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> torch.Tensor:
        """Flattened ``[N]`` tokens -> ``[N, dim]`` final hidden states."""
        cos, sin = self._cos_sin(positions)
        h = self.model.embed_tokens(input_ids)
        for layer, cache in zip(self.model.layers, kv_caches):
            h = layer.forward_paged(h, cos, sin, meta, cache)
        return self.model.norm(h)

    def compute_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden)
