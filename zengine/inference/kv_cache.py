"""Paged KV cache: fixed-size physical blocks plus per-sequence block tables
(the PagedAttention memory model)."""

from __future__ import annotations

import torch

from zengine.inference.sequence import Sequence


class BlockManager:
    """Free-list allocator of physical KV blocks."""

    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self._free: list[int] = list(range(num_blocks - 1, -1, -1))  # pop() -> low ids first

    @property
    def num_free(self) -> int:
        return len(self._free)

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    def can_allocate(self, seq: Sequence, extra_tokens: int = 0) -> bool:
        need = self.blocks_needed(len(seq) + extra_tokens) - len(seq.block_table)
        return need <= self.num_free

    def allocate(self, seq: Sequence, extra_tokens: int = 0) -> None:
        """Grow ``seq.block_table`` to hold ``len(seq) + extra_tokens`` tokens."""
        need = self.blocks_needed(len(seq) + extra_tokens) - len(seq.block_table)
        if need > self.num_free:
            raise RuntimeError("out of KV cache blocks")
        for _ in range(need):
            seq.block_table.append(self._free.pop())

    def free(self, seq: Sequence) -> None:
        self._free.extend(reversed(seq.block_table))
        seq.block_table = []

    def slot(self, seq: Sequence, position: int) -> int:
        return seq.block_table[position // self.block_size] * self.block_size + position % self.block_size


def allocate_kv_caches(
    n_layers: int,
    num_blocks: int,
    block_size: int,
    n_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device | str,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    shape = (num_blocks, block_size, n_kv_heads, head_dim)
    return [
        (torch.zeros(shape, dtype=dtype, device=device), torch.zeros(shape, dtype=dtype, device=device))
        for _ in range(n_layers)
    ]


def blocks_for_memory(
    budget_bytes: int, n_layers: int, block_size: int, n_kv_heads: int, head_dim: int, dtype: torch.dtype
) -> int:
    per_block = 2 * n_layers * block_size * n_kv_heads * head_dim * torch.tensor([], dtype=dtype).element_size()
    return max(budget_bytes // per_block, 1)
