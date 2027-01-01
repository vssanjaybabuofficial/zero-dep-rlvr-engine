"""Kernel dispatch: Triton on CUDA when available, PyTorch reference otherwise.

Set ``ZENGINE_DISABLE_TRITON=1`` to force the reference path (useful for
debugging numerical differences).
"""

from __future__ import annotations

import os

import torch

from zengine.kernels import reference

try:  # pragma: no cover - depends on the machine
    from zengine.kernels import triton_kernels as _tk

    HAS_TRITON = True
except Exception:  # ImportError, or triton present but no usable backend
    _tk = None
    HAS_TRITON = False


def _triton_ok(t: torch.Tensor) -> bool:
    return HAS_TRITON and t.is_cuda and os.environ.get("ZENGINE_DISABLE_TRITON") != "1"


def _pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # Triton kernels have no autograd; training goes through the reference.
    if _triton_ok(x) and not (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad)):
        return _tk.rms_norm(x, weight, eps)
    return reference.rms_norm(x, weight, eps)


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if _triton_ok(gate) and not (torch.is_grad_enabled() and (gate.requires_grad or up.requires_grad)):
        return _tk.swiglu(gate, up)
    return reference.swiglu(gate, up)


store_kv = reference.store_kv


def paged_attention(q, k_cache, v_cache, block_tables, context_lens, query_lens, scale):
    """See :func:`reference.paged_attention`. Pure-decode batches (every
    query length 1) on CUDA use the Triton flash-decoding kernel."""
    if (
        _triton_ok(q)
        and all(ql == 1 for ql in query_lens)
        and _pow2(q.shape[-1])
        and _pow2(k_cache.shape[1])
    ):
        cl = torch.tensor(context_lens, dtype=torch.int32, device=q.device)
        return _tk.paged_decode_attention(q, k_cache, v_cache, block_tables, cl, scale)
    return reference.paged_attention(q, k_cache, v_cache, block_tables, context_lens, query_lens, scale)


__all__ = ["HAS_TRITON", "rms_norm", "swiglu", "store_kv", "paged_attention", "reference"]
