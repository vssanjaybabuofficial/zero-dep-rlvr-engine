"""Offline batched generation with a paged KV cache and continuous batching.

Under tensor parallelism every rank runs this same loop (SPMD): scheduling
is deterministic and logits are all-gathered, so a shared sampling seed
keeps every rank in lockstep with no extra communication.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from zengine.inference.kv_cache import BlockManager, allocate_kv_caches, blocks_for_memory
from zengine.inference.sampler import SamplingParams, sample
from zengine.inference.scheduler import Scheduler
from zengine.inference.sequence import Sequence
from zengine.model.llama import AttentionMetadata, Transformer


@dataclass
class EngineConfig:
    block_size: int = 16
    num_kv_blocks: int | None = None  # None -> size from free GPU memory (or 1024 on CPU)
    gpu_memory_utilization: float = 0.5  # fraction of *free* memory for the KV cache
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    max_model_len: int | None = None
    seed: int = 0
    enable_prefix_caching: bool = True  # share identical prompt prefixes (e.g. a GRPO group)


@dataclass
class GenerationOutput:
    prompt_token_ids: list[int]
    token_ids: list[int]
    logprobs: list[float]
    finish_reason: str


@dataclass
class EngineStats:
    steps: int = 0
    prefill_tokens: int = 0
    decode_tokens: int = 0
    preemptions: int = 0
    prefix_hit_tokens: int = 0  # prompt tokens served from shared cache blocks
    extra: dict = field(default_factory=dict)


class LLMEngine:
    def __init__(self, model: Transformer, config: EngineConfig | None = None, eos_token_ids: list[int] | None = None):
        self.model = model
        self.config = cfg = config or EngineConfig()
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        attn = model.model.layers[0].self_attn
        mcfg = model.cfg
        self.eos = set(eos_token_ids if eos_token_ids is not None else mcfg.eos_token_id)
        self.max_model_len = cfg.max_model_len or mcfg.max_position_embeddings

        num_blocks = cfg.num_kv_blocks
        if num_blocks is None:
            if self.device.type == "cuda":
                free, _ = torch.cuda.mem_get_info(self.device)
                num_blocks = blocks_for_memory(
                    int(free * cfg.gpu_memory_utilization), mcfg.n_layers, cfg.block_size,
                    attn.n_kv, attn.head_dim, self.dtype,
                )
            else:
                num_blocks = 1024
        self.block_manager = BlockManager(num_blocks, cfg.block_size, cfg.enable_prefix_caching)
        self.kv_caches = allocate_kv_caches(
            mcfg.n_layers, num_blocks, cfg.block_size, attn.n_kv, attn.head_dim, self.dtype, self.device
        )
        self.scheduler = Scheduler(self.block_manager, cfg.max_num_seqs, cfg.max_num_batched_tokens)
        gen_device = self.device if self.device.type == "cuda" else "cpu"
        self.generator = torch.Generator(device=gen_device).manual_seed(cfg.seed)
        self.stats = EngineStats()

    # ------------------------------------------------------------------ API
    def add_request(self, prompt_token_ids: list[int], params: SamplingParams, index: int = 0) -> Sequence:
        if not prompt_token_ids:
            raise ValueError("empty prompt")
        seq = Sequence(list(prompt_token_ids), params, request_index=index)
        self.scheduler.add(seq)
        return seq

    def generate(
        self, prompts: list[list[int]], params: SamplingParams | list[SamplingParams] | None = None
    ) -> list[GenerationOutput]:
        params = params or SamplingParams()
        plist = params if isinstance(params, list) else [params] * len(prompts)
        seqs = [self.add_request(p, sp, i) for i, (p, sp) in enumerate(zip(prompts, plist))]
        while self.scheduler.has_work():
            self.step()
        return [
            GenerationOutput(s.prompt_token_ids, s.output_token_ids, s.output_logprobs, s.finish_reason or "")
            for s in seqs
        ]

    # ------------------------------------------------------------------ core
    @torch.no_grad()
    def step(self) -> list[Sequence]:
        batch = self.scheduler.schedule()
        if not batch:
            raise RuntimeError("scheduler produced an empty batch; KV cache too small")
        bm = self.block_manager
        ids: list[int] = []
        pos: list[int] = []
        slots: list[int] = []
        qlens: list[int] = []
        clens: list[int] = []
        for seq in batch:
            s, e = seq.num_computed_tokens, len(seq)
            ids += seq.token_ids[s:e]
            pos += range(s, e)
            slots += [bm.slot(seq, p) for p in range(s, e)]
            qlens.append(e - s)
            clens.append(e)
            if seq.output_token_ids and e - s == 1:
                self.stats.decode_tokens += 1
            else:
                self.stats.prefill_tokens += e - s

        width = max(len(s.block_table) for s in batch)
        bt = torch.zeros(len(batch), width, dtype=torch.int32)
        for i, s in enumerate(batch):
            bt[i, : len(s.block_table)] = torch.tensor(s.block_table, dtype=torch.int32)
        dev = self.device
        meta = AttentionMetadata(
            slot_mapping=torch.tensor(slots, dtype=torch.long, device=dev),
            block_tables=bt.to(dev),
            context_lens=clens,
            query_lens=qlens,
        )
        hidden = self.model.forward_paged(
            torch.tensor(ids, dtype=torch.long, device=dev), torch.tensor(pos, dtype=torch.long, device=dev),
            meta, self.kv_caches,
        )
        last = torch.tensor(qlens, device=dev).cumsum(0) - 1
        logits = self.model.compute_logits(hidden[last])
        params = [s.params for s in batch]
        histories = [s.token_ids for s in batch] if any(p.repetition_penalty != 1.0 for p in params) else None
        tokens, logprobs = sample(logits, params, self.generator, histories)

        finished = []
        for seq, t, lp in zip(batch, tokens.tolist(), logprobs.tolist()):
            seq.num_computed_tokens = len(seq)
            seq.output_token_ids.append(t)
            seq.output_logprobs.append(lp)
            reason = self._finish_reason(seq, t)
            if reason:
                self.scheduler.finish(seq, reason)
                finished.append(seq)
        self.stats.steps += 1
        self.stats.preemptions = self.scheduler.num_preemptions
        self.stats.prefix_hit_tokens = self.block_manager.prefix_hit_tokens
        return finished

    def _finish_reason(self, seq: Sequence, token: int) -> str | None:
        p = seq.params
        if token in p.stop_token_ids or (not p.ignore_eos and token in self.eos):
            return "stop"
        if len(seq.output_token_ids) >= p.max_tokens or len(seq) >= self.max_model_len:
            return "length"
        return None
