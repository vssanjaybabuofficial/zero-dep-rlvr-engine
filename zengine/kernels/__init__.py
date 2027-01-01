"""Kernel dispatch: Triton on CUDA when available, PyTorch reference otherwise.

Environment switches:

* ``ZENGINE_DISABLE_TRITON=1`` forces every reference path (useful for
  debugging numerical differences).
* ``ZENGINE_TRITON_PREFILL=1`` opts in to the Triton varlen prefill
  attention kernel. It is off by default: it passes parity tests, but on
  T4 (sm75) Triton emits no tensor-core instructions and the kernel is 5-20x
  slower than PyTorch SDPA. It has not been benchmarked on Ampere+, where
  Triton does use tensor cores. See docs/ARCHITECTURE.md.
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


def _prefill_supported(q: torch.Tensor, k_cache_dtype: torch.dtype) -> bool:
    if os.environ.get("ZENGINE_TRITON_PREFILL") != "1":
        return False
    if q.dtype != k_cache_dtype:
        return False  # e.g. fp16 queries under autocast with an fp32 cache
    if q.shape[-1] < 16:
        return False  # tl.dot needs every tile dimension >= 16
    if q.dtype == torch.bfloat16:
        # bf16 tensor-core dots need Ampere+; older GPUs use the reference.
        return torch.cuda.get_device_capability(q.device)[0] >= 8
    return q.dtype in (torch.float16, torch.float32)


def paged_attention(q, k_cache, v_cache, block_tables, context_lens, query_lens, scale):
    """See :func:`reference.paged_attention`. On CUDA, pure-decode batches use
    the Triton flash-decoding kernel and batches containing prompts use the
    Triton varlen prefill kernel (both read K/V straight from the pages)."""
    if _triton_ok(q) and _pow2(q.shape[-1]) and _pow2(k_cache.shape[1]):
        cl = torch.tensor(context_lens, dtype=torch.int32, device=q.device)
        if all(ql == 1 for ql in query_lens):
            return _tk.paged_decode_attention(q, k_cache, v_cache, block_tables, cl, scale)
        if _prefill_supported(q, k_cache.dtype):
            cu = torch.tensor([0, *query_lens], dtype=torch.int32, device=q.device).cumsum(0, dtype=torch.int32)
            return _tk.paged_prefill_attention(
                q, k_cache, v_cache, block_tables, cu, cl, max(query_lens), scale
            )
    return reference.paged_attention(q, k_cache, v_cache, block_tables, context_lens, query_lens, scale)


__all__ = ["HAS_TRITON", "rms_norm", "swiglu", "store_kv", "paged_attention", "reference"]
