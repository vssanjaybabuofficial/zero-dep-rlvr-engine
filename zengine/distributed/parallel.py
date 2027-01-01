"""Megatron-style tensor parallelism on plain ``torch.distributed``.

With a world size of 1 (or no process group) every layer degenerates to its
ordinary single-device counterpart, so the model code is identical for both.

Every parallel module exposes ``weight_loader(param, full_tensor)`` which
slices an unsharded checkpoint tensor down to this rank's shard.
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- process group
def init_distributed(backend: str | None = None) -> tuple[int, int]:
    """Initialize from ``torchrun`` env vars; no-op for single process.
    Returns ``(rank, world_size)``."""
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world == 1:
        return 0, 1
    backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
    dist.init_process_group(backend)
    if backend == "nccl":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    return dist.get_rank(), dist.get_world_size()


def tp_rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def tp_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def _divide(a: int, b: int) -> int:
    if a % b:
        raise ValueError(f"{a} is not divisible by tensor-parallel size {b}")
    return a // b


# ------------------------------------------------- autograd-aware collectives
class _AllReduce(torch.autograd.Function):
    """Forward: sum over ranks. Backward: identity (each rank's grad is
    already the full grad w.r.t. its replicated output)."""

    @staticmethod
    def forward(ctx, x):
        x = x.clone()
        dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, g):
        return g


class _CopyToParallel(torch.autograd.Function):
    """Forward: identity. Backward: all-reduce. Placed where a replicated
    activation enters a column-parallel region."""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, g):
        g = g.clone()
        dist.all_reduce(g)
        return g


class _AllGatherLast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        parts = [torch.empty_like(x) for _ in range(tp_size())]
        dist.all_gather(parts, x.contiguous())
        return torch.cat(parts, dim=-1)

    @staticmethod
    def backward(ctx, g):
        return g.chunk(tp_size(), dim=-1)[tp_rank()].contiguous()


def all_reduce(x: torch.Tensor) -> torch.Tensor:
    return _AllReduce.apply(x) if tp_size() > 1 else x


def copy_to_parallel(x: torch.Tensor) -> torch.Tensor:
    return _CopyToParallel.apply(x) if tp_size() > 1 else x


def all_gather_last_dim(x: torch.Tensor) -> torch.Tensor:
    return _AllGatherLast.apply(x) if tp_size() > 1 else x


# ----------------------------------------------------------------- layers
class ColumnParallelLinear(nn.Module):
    """``Y = X A^T`` with A split along output features. Output stays sharded
    unless ``gather_output``."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False, gather_output: bool = False):
        super().__init__()
        self.tp, self.rank = tp_size(), tp_rank()
        self.out_local = _divide(out_features, self.tp)
        self.gather_output = gather_output
        self.weight = nn.Parameter(torch.empty(self.out_local, in_features))
        self.bias = nn.Parameter(torch.zeros(self.out_local)) if bias else None
        nn.init.normal_(self.weight, std=0.02)

    def weight_loader(self, param: nn.Parameter, full: torch.Tensor) -> None:
        shard = full.narrow(0, self.rank * self.out_local, self.out_local)
        param.data.copy_(shard)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(copy_to_parallel(x), self.weight, self.bias)
        return all_gather_last_dim(y) if self.gather_output else y


class RowParallelLinear(nn.Module):
    """``Y = X A^T`` with A split along input features; partial results are
    summed with an all-reduce. Input must already be sharded (the output of
    a ColumnParallelLinear)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = False):
        super().__init__()
        self.tp, self.rank = tp_size(), tp_rank()
        self.in_local = _divide(in_features, self.tp)
        self.weight = nn.Parameter(torch.empty(out_features, self.in_local))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.normal_(self.weight, std=0.02)

    def weight_loader(self, param: nn.Parameter, full: torch.Tensor) -> None:
        if param is self.bias:
            param.data.copy_(full)
        else:
            param.data.copy_(full.narrow(1, self.rank * self.in_local, self.in_local))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = all_reduce(F.linear(x, self.weight))
        return y + self.bias if self.bias is not None else y


class VocabParallelEmbedding(nn.Module):
    """Embedding table split along the vocabulary. Each rank looks up the
    ids it owns, zeroes the rest, and the ranks all-reduce."""

    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        self.tp, self.rank = tp_size(), tp_rank()
        self.vocab_local = _divide(vocab_size, self.tp)
        self.start = self.rank * self.vocab_local
        self.weight = nn.Parameter(torch.empty(self.vocab_local, dim))
        nn.init.normal_(self.weight, std=0.02)

    def weight_loader(self, param: nn.Parameter, full: torch.Tensor) -> None:
        param.data.copy_(full.narrow(0, self.start, self.vocab_local))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if self.tp == 1:
            return F.embedding(ids, self.weight)
        local = ids - self.start
        mask = (local < 0) | (local >= self.vocab_local)
        out = F.embedding(local.masked_fill(mask, 0), self.weight)
        out = out.masked_fill(mask.unsqueeze(-1), 0.0)
        return all_reduce(out)
