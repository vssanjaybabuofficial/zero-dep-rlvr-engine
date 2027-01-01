"""Pure-PyTorch reference implementations. They define the semantics every
Triton kernel must match and run on any device (CPU, CUDA, MPS)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return xf.to(x.dtype) * weight


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def store_kv(
    k_cache: torch.Tensor, v_cache: torch.Tensor, k: torch.Tensor, v: torch.Tensor, slot_mapping: torch.Tensor
) -> None:
    """Write new K/V (``[T, KVH, D]``) into the paged cache
    (``[num_blocks, block_size, KVH, D]``) at flat slot indices."""
    nb, bs, kvh, d = k_cache.shape
    k_cache.view(nb * bs, kvh, d).index_copy_(0, slot_mapping, k.to(k_cache.dtype))
    v_cache.view(nb * bs, kvh, d).index_copy_(0, slot_mapping, v.to(v_cache.dtype))


def paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: list[int],
    query_lens: list[int],
    scale: float,
) -> torch.Tensor:
    """Causal attention over a paged KV cache for a ragged batch.

    q: ``[T, H, D]``, the new query tokens of every sequence concatenated.
    Sequence ``i`` contributes ``query_lens[i]`` queries, which are the last
    tokens of its ``context_lens[i]`` cached tokens (so prefill, chunked
    prefill and decode are all the same code path).
    """
    _, bs, kvh, d = k_cache.shape
    h = q.shape[1]
    group = h // kvh
    out = torch.empty_like(q)
    start = 0
    for i, (ql, cl) in enumerate(zip(query_lens, context_lens)):
        nblk = (cl + bs - 1) // bs
        blocks = block_tables[i, :nblk]
        k = k_cache[blocks].reshape(-1, kvh, d)[:cl]
        v = v_cache[blocks].reshape(-1, kvh, d)[:cl]
        if group > 1:
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
        qi = q[start : start + ql].transpose(0, 1)  # [H, ql, D]
        qpos = torch.arange(cl - ql, cl, device=q.device)
        kpos = torch.arange(cl, device=q.device)
        mask = kpos[None, :] <= qpos[:, None]  # True = attend
        o = F.scaled_dot_product_attention(
            qi, k.transpose(0, 1).to(q.dtype), v.transpose(0, 1).to(q.dtype), attn_mask=mask, scale=scale
        )
        out[start : start + ql] = o.transpose(0, 1)
        start += ql
    return out
