"""Continuous-batching scheduler.

Every step runs one decode token for each running sequence and admits
waiting sequences (full prefill) while token and sequence budgets allow, so
prefills and decodes share one ragged batch. When the KV cache runs out,
the most recently admitted sequence is preempted: its blocks are freed and
it is recomputed from scratch later (vLLM's *recompute* policy).
"""

from __future__ import annotations

from collections import deque

from zengine.inference.kv_cache import BlockManager
from zengine.inference.sequence import Sequence, SequenceStatus


class Scheduler:
    def __init__(self, block_manager: BlockManager, max_num_seqs: int, max_num_batched_tokens: int):
        self.bm = block_manager
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq: Sequence) -> None:
        if self.bm.blocks_needed(len(seq) + seq.params.max_tokens) > self.bm.num_blocks:
            raise ValueError(
                f"sequence {seq.seq_id} needs more KV blocks than the whole cache has; "
                "raise num_kv_blocks or lower max_tokens"
            )
        self.waiting.append(seq)

    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def _preempt(self, seq: Sequence) -> None:
        self.running.remove(seq)
        self.bm.free(seq)
        seq.reset_for_recompute()
        self.waiting.appendleft(seq)
        self.num_preemptions += 1

    def schedule(self) -> list[Sequence]:
        batch: list[Sequence] = []
        budget = self.max_num_batched_tokens

        # 1) Decode step for running sequences, preempting from the back.
        for seq in list(self.running):
            if seq not in self.running:  # preempted earlier in this loop
                continue
            while not self.bm.can_allocate(seq):
                victim = self.running[-1]
                self._preempt(victim)
                if victim is seq:
                    break
            else:
                self.bm.allocate(seq)
                batch.append(seq)
                budget -= seq.num_uncomputed

        # 2) Admit waiting sequences (prefill) while budgets allow.
        while self.waiting and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            n = seq.num_uncomputed
            if batch and n > budget:
                break
            if not self.bm.can_allocate(seq):
                break
            self.waiting.popleft()
            self.bm.allocate(seq)
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            batch.append(seq)
            budget -= n
        return batch

    def finish(self, seq: Sequence, reason: str) -> None:
        seq.status = SequenceStatus.FINISHED
        seq.finish_reason = reason
        self.running.remove(seq)
        self.bm.free(seq)
