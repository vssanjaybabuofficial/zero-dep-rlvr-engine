"""LoRA adapters (Hu et al., 2021) for the tensor-parallel linear layers.

``y = W x + (alpha / r) * B A x`` with ``W`` frozen, ``A`` of shape ``[r, in]``
and ``B`` of shape ``[out, r]``. ``B`` starts at zero, so an adapted model
initially equals the base model.

Tensor parallelism. The adapter follows the sharding of the layer it wraps:

* column-parallel (output split): ``A`` is replicated and ``B`` is split
  along outputs. ``A x`` is identical on all ranks; its gradient is summed
  across ranks by ``copy_to_parallel``.
* row-parallel (input split): ``A`` is split along inputs and ``B`` is
  replicated. Partial ``A x`` products are summed with ``all_reduce``.

For RL with a KL penalty, the frozen base model *is* the reference policy:
use :func:`disable_lora` instead of keeping a second copy of the weights.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from zengine.distributed.parallel import ColumnParallelLinear, RowParallelLinear, all_reduce, copy_to_parallel
from zengine.utils.safetensors import load_file, save_file

DEFAULT_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Module, r: int, alpha: float, dropout: float = 0.0, dtype: torch.dtype | None = None):
        super().__init__()
        if isinstance(base, ColumnParallelLinear):
            if base.gather_output:
                raise ValueError("LoRA on a gather_output layer (lm_head) is not supported")
            self.kind = "column"
            a_shape, b_shape = (r, base.weight.shape[1]), (base.weight.shape[0], r)
        elif isinstance(base, RowParallelLinear):
            self.kind = "row"
            a_shape, b_shape = (r, base.weight.shape[1]), (base.weight.shape[0], r)
        else:
            raise TypeError(f"cannot apply LoRA to {type(base).__name__}")
        base.requires_grad_(False)
        self.base = base
        self.r = r
        self.scaling = alpha / r
        w = base.weight
        dt = dtype or w.dtype  # e.g. fp32 adapters on an fp16 frozen base (use with autocast)
        self.lora_A = nn.Parameter(torch.empty(a_shape, device=w.device, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(b_shape, device=w.device, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.enabled or self.merged:
            return y
        h = F.linear(self.dropout(x), self.lora_A)
        h = copy_to_parallel(h) if self.kind == "column" else all_reduce(h)
        return y + F.linear(h, self.lora_B) * self.scaling

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling  # local shard shape in both layouts

    @torch.no_grad()
    def merge(self) -> None:
        if not self.merged:
            self.base.weight += self.delta_weight().to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= self.delta_weight().to(self.base.weight.dtype)
            self.merged = False

    # checkpoint tensors are unsharded; slice to this rank like the base layer does
    def shard_loader(self, name: str, full: torch.Tensor) -> torch.Tensor:
        b = self.base
        if self.kind == "column" and name == "lora_B":
            return full.narrow(0, b.rank * b.out_local, b.out_local)
        if self.kind == "row" and name == "lora_A":
            return full.narrow(1, b.rank * b.in_local, b.in_local)
        return full


def apply_lora(
    model: nn.Module,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    targets: tuple[str, ...] = DEFAULT_TARGETS,
    dtype: torch.dtype | None = None,
) -> nn.Module:
    """Wrap every linear whose attribute name is in ``targets`` and freeze all
    non-LoRA parameters. Call after loading base weights and before creating
    the optimizer (the trainer optimizes only ``requires_grad`` parameters).

    ``dtype`` sets the adapter dtype. The usual mixed-precision setup is an
    fp16/bf16 frozen base with fp32 adapters, trained under autocast
    (``GRPOConfig(amp=...)``)."""
    model.requires_grad_(False)
    n = 0
    for module in list(model.modules()):
        for name, child in list(module.named_children()):
            if name in targets and isinstance(child, (ColumnParallelLinear, RowParallelLinear)):
                setattr(module, name, LoRALinear(child, r, alpha, dropout, dtype))
                n += 1
    if n == 0:
        raise ValueError(f"no layers matched targets {targets}")
    return model


def lora_modules(model: nn.Module) -> Iterator[tuple[str, LoRALinear]]:
    for name, m in model.named_modules():
        if isinstance(m, LoRALinear):
            yield name, m


def has_lora(model: nn.Module) -> bool:
    return any(True for _ in lora_modules(model))


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for _, m in lora_modules(model) for p in (m.lora_A, m.lora_B)]


@contextmanager
def disable_lora(model: nn.Module):
    """Run the frozen base model (e.g. for reference-policy logprobs)."""
    mods = [m for _, m in lora_modules(model)]
    if any(m.merged for m in mods):
        raise RuntimeError("unmerge LoRA before disabling it")
    prev = [m.enabled for m in mods]
    for m in mods:
        m.enabled = False
    try:
        yield model
    finally:
        for m, p in zip(mods, prev):
            m.enabled = p


def merge_lora(model: nn.Module) -> None:
    """Fold adapters into the base weights (faster inference, export)."""
    for _, m in lora_modules(model):
        m.merge()


def unmerge_lora(model: nn.Module) -> None:
    for _, m in lora_modules(model):
        m.unmerge()


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """This rank's adapter tensors (local shards under tensor parallelism)."""
    return {f"{n}.{p}": getattr(m, p).detach() for n, m in lora_modules(model) for p in ("lora_A", "lora_B")}


def save_lora(model: nn.Module, path: str | Path, metadata: dict[str, str] | None = None) -> None:
    save_file(lora_state_dict(model), path, metadata)


@torch.no_grad()
def load_lora(model: nn.Module, path_or_state: str | Path | dict[str, torch.Tensor], sharded: bool = False) -> None:
    """Load adapter tensors. Unsharded tensors (the default) are sliced to
    this rank's shard; ``sharded=True`` loads a rank's own saved shards as-is."""
    state = path_or_state if isinstance(path_or_state, dict) else load_file(path_or_state)
    mods = dict(lora_modules(model))
    seen = set()
    for key, full in state.items():
        mod_name, pname = key.rsplit(".", 1)
        m = mods[mod_name]
        getattr(m, pname).copy_(full if sharded else m.shard_loader(pname, full))
        seen.add(key)
    missing = [f"{n}.{p}" for n in mods for p in ("lora_A", "lora_B") if f"{n}.{p}" not in seen]
    if missing:
        raise KeyError(f"missing LoRA tensors: {missing[:6]}")
