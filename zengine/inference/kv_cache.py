"""Paged KV cache: fixed-size physical blocks plus per-sequence block tables
(the PagedAttention memory model)."""

from __future__ import annotations

import torch

from zengine.inference.sequence import Sequence


class BlockManager:
    """Ref-counted allocator of physical KV blocks with prefix caching.

    Prefix caching: a *full* block of tokens is identified by
    ``(parent_block_id, token_tuple)``. That is exact (no hashing, no
    collisions) because a block id names one specific prefix while it is
    referenced. A new sequence reuses every cached leading block and starts
    computing after them. This is what makes GRPO cheap: the G samples of a
    prompt share the prompt's KV blocks, so the prompt is prefilled once
    instead of G times.

    Only blocks that end before the sequence's last token are shared. Every
    sequence therefore computes at least one token (to get logits) and
    writes only into private blocks, so shared blocks are immutable and no
    copy-on-write is ever needed. Sharers admitted in the *same* step as
    the block's owner read correct values too, because each layer stores
    all new K/V before running attention.
    """

    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching: bool = True):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self._free: list[int] = list(range(num_blocks - 1, -1, -1))  # pop() -> low ids first
        self._ref = [0] * num_blocks
        self._cache: dict[tuple[int, tuple[int, ...]], int] = {}
        self._key_of: dict[int, tuple[int, tuple[int, ...]]] = {}
        self.prefix_hit_tokens = 0

    @property
    def num_free(self) -> int:
        return len(self._free)

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)

    # ------------------------------------------------------------ prefix cache
    def _shareable_chunks(self, seq: Sequence) -> list[tuple[int, ...]]:
        toks, bs = seq.token_ids, self.block_size
        n = (len(toks) - 1) // bs  # full blocks strictly before the last token
        return [tuple(toks[i * bs : (i + 1) * bs]) for i in range(n)]

    def _match(self, seq: Sequence) -> list[int]:
        if not self.enable_prefix_caching or seq.block_table:
            return []
        hits, parent = [], -1
        for chunk in self._shareable_chunks(seq):
            blk = self._cache.get((parent, chunk))
            if blk is None:
                break
            hits.append(blk)
            parent = blk
        return hits

    # ------------------------------------------------------------ allocation
    def can_allocate(self, seq: Sequence, extra_tokens: int = 0) -> bool:
        need = self.blocks_needed(len(seq) + extra_tokens) - len(seq.block_table) - len(self._match(seq))
        return need <= self.num_free

    def allocate(self, seq: Sequence, extra_tokens: int = 0) -> None:
        """Grow ``seq.block_table`` to hold ``len(seq) + extra_tokens`` tokens.
        On first allocation, reuse cached prefix blocks and mark their
        tokens as already computed."""
        first = not seq.block_table
        hits = self._match(seq)
        need = self.blocks_needed(len(seq) + extra_tokens) - len(seq.block_table) - len(hits)
        if need > self.num_free:
            raise RuntimeError("out of KV cache blocks")
        for blk in hits:
            self._ref[blk] += 1
            seq.block_table.append(blk)
        if hits:
            seq.num_computed_tokens = max(seq.num_computed_tokens, len(hits) * self.block_size)
            self.prefix_hit_tokens += len(hits) * self.block_size
        for _ in range(need):
            blk = self._free.pop()
            self._ref[blk] = 1
            seq.block_table.append(blk)
        if first and self.enable_prefix_caching:  # publish this sequence's new full prefix blocks
            parent = seq.block_table[len(hits) - 1] if hits else -1
            for i, chunk in enumerate(self._shareable_chunks(seq)[len(hits):], start=len(hits)):
                blk = seq.block_table[i]
                key = (parent, chunk)
                if key not in self._cache:
                    self._cache[key] = blk
                    self._key_of[blk] = key
                parent = blk

    def free(self, seq: Sequence) -> None:
        for blk in reversed(seq.block_table):  # children before parents
            self._ref[blk] -= 1
            if self._ref[blk] == 0:
                key = self._key_of.pop(blk, None)
                if key is not None and self._cache.get(key) == blk:
                    del self._cache[key]
                self._free.append(blk)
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
