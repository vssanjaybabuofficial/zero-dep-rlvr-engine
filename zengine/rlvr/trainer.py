"""On-policy GRPO trainer: rollout -> verify -> advantages -> update.

The inference engine wraps the *same* ``nn.Module`` that is being trained,
so every rollout uses the latest weights with no weight-sync step. Under
tensor parallelism the parallel layers' autograd-aware collectives make the
same loop work unchanged on every rank.
"""

from __future__ import annotations

import copy
import contextlib
from pathlib import Path
import math
import random
import time
from dataclasses import dataclass, field
from typing import Iterator

import torch

from zengine.inference.engine import EngineConfig, LLMEngine
from zengine.inference.sampler import SamplingParams
from zengine.distributed.parallel import tp_rank, tp_size
from zengine.lora import disable_lora, has_lora, load_lora, save_lora
from zengine.utils.safetensors import load_file, save_file
from zengine.model.llama import Transformer
from zengine.rlvr.grpo import chunked_token_logprobs, group_advantages, policy_loss, token_logprobs
from zengine.rlvr.verifiers import Verifier, verify_batch


@dataclass
class GRPOConfig:
    group_size: int = 8
    max_new_tokens: int = 256
    temperature: float = 1.0
    top_p: float = 1.0
    lr: float = 1e-6
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.99)
    max_grad_norm: float = 1.0
    clip_eps: float = 0.2
    clip_eps_high: float | None = None
    kl_coef: float = 0.0
    loss_agg: str = "token_mean"
    scale_adv_by_std: bool = True
    ppo_epochs: int = 1
    micro_batch_size: int = 16
    drop_zero_variance_groups: bool = False
    # DAPO dynamic sampling: drop groups whose rewards are all equal (zero
    # advantage, no learning signal) and refill the batch with fresh prompts
    # from the `refill` iterator passed to train_step.
    # Memory: LM-head logprobs in chunks over completion tokens only (0 = full
    # [B, T, vocab] logits), and per-layer activation recomputation.
    # Mixed precision: "fp16" or "bf16" autocast for rollouts and training.
    # Trainable parameters must be fp32; frozen ones (a LoRA base) may be
    # half precision. fp16 adds dynamic loss scaling. None = off.
    amp: str | None = None
    logprob_chunk_size: int = 1024
    gradient_checkpointing: bool = False
    dynamic_sampling: bool = False
    max_refill_rounds: int = 4
    verifier_workers: int = 8
    prompt_key: str = "prompt"
    # Wrap prompts with the tokenizer's chat template (instruct models). An
    # example may also carry a ready-made "messages" list.
    use_chat_template: bool = False
    system_prompt: str | None = None
    seed: int = 0
    engine: EngineConfig = field(default_factory=EngineConfig)


@dataclass
class Rollout:
    example: dict
    prompt_ids: list[int]
    completion_ids: list[int]
    text: str
    reward: float
    advantage: float = 0.0


class GRPOTrainer:
    def __init__(
        self,
        model: Transformer,
        tokenizer,
        verifier: Verifier,
        config: GRPOConfig | None = None,
        ref_model: Transformer | None = None,
        optimizer: torch.optim.Optimizer | None = None,
    ):
        self.model = model
        self.tok = tokenizer
        self.verifier = verifier
        self.cfg = cfg = config or GRPOConfig()
        eos = {tokenizer.eos_token_id, *model.cfg.eos_token_id} - {None}
        self.engine = LLMEngine(model, cfg.engine, eos_token_ids=sorted(eos))
        # With LoRA the frozen base *is* the reference policy, so no copy is kept.
        self._ref_is_base = cfg.kl_coef > 0 and ref_model is None and has_lora(model)
        if cfg.kl_coef > 0 and ref_model is None and not self._ref_is_base:
            ref_model = copy.deepcopy(model)
        self.ref_model = ref_model.eval().requires_grad_(False) if ref_model is not None else None
        self.optimizer = optimizer or torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay,
        )
        self.device_type = next(model.parameters()).device.type
        if cfg.amp not in (None, "fp16", "bf16"):
            raise ValueError("amp must be None, 'fp16' or 'bf16'")
        self.amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(cfg.amp)
        if self.amp_dtype is not None and any(p.dtype != torch.float32 for p in model.parameters() if p.requires_grad):
            raise ValueError("amp expects fp32 master weights for trainable parameters "
                             "(load in float32, or use LoRA with dtype=torch.float32 on a half-precision base)")
        use_scaler = cfg.amp == "fp16" and self.device_type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda") if use_scaler else None
        self.pad_id = getattr(tokenizer, "pad_token_id", None) or 0
        model.gradient_checkpointing = cfg.gradient_checkpointing
        self.rng = random.Random(cfg.seed)
        self.global_step = 0

    # ----------------------------------------------------------- rollouts
    def autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.autocast(self.device_type, dtype=self.amp_dtype)

    def encode_prompt(self, example: dict) -> list[int]:
        if not self.cfg.use_chat_template:
            return self.tok.encode(example[self.cfg.prompt_key])
        messages = example.get("messages")
        if messages is None:
            messages = [{"role": "user", "content": example[self.cfg.prompt_key]}]
            if self.cfg.system_prompt:
                messages.insert(0, {"role": "system", "content": self.cfg.system_prompt})
        text = self.tok.apply_chat_template(messages, add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False)  # the template already has BOS

    def rollout(self, examples: list[dict]) -> list[Rollout]:
        g = self.cfg.group_size
        prompts = [self.encode_prompt(ex) for ex in examples]
        rep_prompts = [p for p in prompts for _ in range(g)]
        sp = SamplingParams(temperature=self.cfg.temperature, top_p=self.cfg.top_p, max_tokens=self.cfg.max_new_tokens)
        self.model.eval()
        with self.autocast():
            outs = self.engine.generate(rep_prompts, sp)
        texts = [self._decode(o.token_ids) for o in outs]
        rep_examples = [ex for ex in examples for _ in range(g)]
        rewards = verify_batch(self.verifier, texts, rep_examples, self.cfg.verifier_workers)
        adv = group_advantages(torch.tensor(rewards), g, self.cfg.scale_adv_by_std)
        return [
            Rollout(ex, p, o.token_ids, t, r, a)
            for ex, p, o, t, r, a in zip(rep_examples, rep_prompts, outs, texts, rewards, adv.tolist())
        ]

    def _decode(self, ids: list[int]) -> str:
        stop = self.engine.eos
        return self.tok.decode([t for t in ids if t not in stop])

    # ----------------------------------------------------------- batching
    def _collate(self, rollouts: list[Rollout]):
        dev = next(self.model.parameters()).device
        seqs = [r.prompt_ids + r.completion_ids for r in rollouts]
        width = max(map(len, seqs))
        ids = torch.full((len(seqs), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros(len(seqs), width - 1)
        for i, (r, s) in enumerate(zip(rollouts, seqs)):
            ids[i, : len(s)] = torch.tensor(s)
            # target position j predicts token j+1; completion tokens start at len(prompt)
            mask[i, len(r.prompt_ids) - 1 : len(s) - 1] = 1.0
        adv = torch.tensor([r.advantage for r in rollouts])
        return ids.to(dev), mask.to(dev), adv.to(dev)

    def _token_logprobs(self, model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        with self.autocast():
            if self.cfg.logprob_chunk_size > 0:
                return chunked_token_logprobs(model, ids, mask, self.cfg.logprob_chunk_size)
            return token_logprobs(model(ids), ids)

    @torch.no_grad()
    def _logprobs(self, model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mb = self.cfg.micro_batch_size
        return torch.cat([self._token_logprobs(model, ids[i : i + mb], mask[i : i + mb]) for i in range(0, len(ids), mb)])

    # ----------------------------------------------------------- update
    def _split_groups(self, rollouts: list[Rollout]) -> tuple[list[list[Rollout]], list[bool]]:
        g = self.cfg.group_size
        groups = [rollouts[i : i + g] for i in range(0, len(rollouts), g)]
        zero_var = [len({r.reward for r in grp}) == 1 for grp in groups]
        return groups, zero_var

    def train_step(self, examples: list[dict], refill: Iterator[dict] | None = None) -> dict[str, float]:
        """One GRPO update on ``examples`` (one group of ``group_size``
        rollouts each). With ``dynamic_sampling`` and a ``refill`` iterator,
        zero-variance groups are replaced by groups from fresh prompts until
        the batch is full again or ``max_refill_rounds`` is reached."""
        cfg = self.cfg
        t0 = time.perf_counter()
        rollouts = self.rollout(examples)
        rewards = torch.tensor([r.reward for r in rollouts]).view(-1, cfg.group_size)
        groups, zero_var = self._split_groups(rollouts)
        metrics: dict[str, float] = {
            # first-round statistics: an unbiased view of current policy quality
            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std(unbiased=False)),
            "frac_zero_variance_groups": sum(zero_var) / len(zero_var),
            "completion_len": sum(len(r.completion_ids) for r in rollouts) / len(rollouts),
        }

        if cfg.dynamic_sampling or cfg.drop_zero_variance_groups:
            kept = [grp for grp, z in zip(groups, zero_var) if not z]
            rounds = prompts_used = 0
            if cfg.dynamic_sampling and refill is not None:
                while len(kept) < len(examples) and rounds < cfg.max_refill_rounds:
                    # oversample by the observed zero-variance rate, at least the deficit
                    keep_rate = max(len(kept), 1) / max(len(groups), 1)
                    want = min(4 * len(examples), max(1, round((len(examples) - len(kept)) / max(keep_rate, 0.25))))
                    fresh = [ex for _, ex in zip(range(want), refill)]
                    if not fresh:
                        break
                    more, more_zero = self._split_groups(self.rollout(fresh))
                    groups += more
                    kept += [grp for grp, z in zip(more, more_zero) if not z]
                    rounds += 1
                    prompts_used += len(fresh)
            kept = kept[: len(examples)]
            metrics.update(groups_kept=float(len(kept)), refill_rounds=float(rounds), refill_prompts=float(prompts_used))
            if not kept:
                self.global_step += 1
                metrics["time_rollout_s"] = time.perf_counter() - t0
                return metrics | {"skipped": 1.0}
            rollouts = [r for grp in kept for r in grp]
        metrics["time_rollout_s"] = time.perf_counter() - t0

        ids, mask, adv = self._collate(rollouts)
        self.model.eval()
        old_lp = self._logprobs(self.model, ids, mask)
        if self.ref_model is not None:
            ref_lp = self._logprobs(self.ref_model, ids, mask)
        elif self._ref_is_base:
            with disable_lora(self.model):
                ref_lp = self._logprobs(self.model, ids, mask)
        else:
            ref_lp = None

        self.model.train()
        mb = cfg.micro_batch_size
        denom = float(mask.sum()) if cfg.loss_agg == "token_mean" else float(len(rollouts))
        agg: dict[str, float] = {}
        n_micro = 0
        for _ in range(cfg.ppo_epochs):
            order = list(range(len(rollouts)))
            self.rng.shuffle(order)
            self.optimizer.zero_grad(set_to_none=True)
            total = 0.0
            for s in range(0, len(order), mb):
                idx = torch.tensor(order[s : s + mb], device=ids.device)
                lp = self._token_logprobs(self.model, ids[idx], mask[idx])
                loss, m = policy_loss(
                    lp, old_lp[idx], adv[idx], mask[idx],
                    clip_eps=cfg.clip_eps, clip_eps_high=cfg.clip_eps_high,
                    ref_logprobs=ref_lp[idx] if ref_lp is not None else None, kl_coef=cfg.kl_coef,
                    loss_agg=cfg.loss_agg, denominator=denom,
                )
                (self.scaler.scale(loss) if self.scaler else loss).backward()
                total += float(loss.detach())
                for k, v in m.items():
                    agg[k] = agg.get(k, 0.0) + v
                n_micro += 1
            if self.scaler:
                self.scaler.unscale_(self.optimizer)
            gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
            if self.scaler:  # skips the step if gradients overflowed
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
        self.model.eval()
        self.global_step += 1
        metrics.update({k: v / n_micro for k, v in agg.items()})
        metrics.update(loss=total, grad_norm=float(gn) if math.isfinite(float(gn)) else float("nan"))
        metrics["time_step_s"] = time.perf_counter() - t0
        return metrics

    # ----------------------------------------------------------- checkpoints
    def save_checkpoint(self, path: str | Path) -> Path:
        """Save trainable weights (LoRA adapters, or the full model), optimizer
        state, step counter and RNG states, so training resumes exactly."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        rank, world = tp_rank(), tp_size()
        suffix = f".rank{rank}" if world > 1 else ""
        if has_lora(self.model):
            save_lora(self.model, path / f"adapter{suffix}.safetensors")
        else:
            state = {k: v for k, v in self.model.state_dict().items()
                     if not (self.model.cfg.tie_word_embeddings and k == "lm_head.weight")}
            save_file(state, path / f"model{suffix}.safetensors")
        torch.save({
            "optimizer": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "py_rng": self.rng.getstate(),
            "torch_rng": torch.get_rng_state(),
            "engine_rng": self.engine.generator.get_state(),
            "tp_size": world,
            "scaler": self.scaler.state_dict() if self.scaler else None,
        }, path / f"trainer_state{suffix}.pt")
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        path = Path(path)
        rank, world = tp_rank(), tp_size()
        suffix = f".rank{rank}" if world > 1 else ""
        if has_lora(self.model):
            load_lora(self.model, path / f"adapter{suffix}.safetensors", sharded=world > 1)
        else:
            self.model.load_state_dict(load_file(path / f"model{suffix}.safetensors"), strict=False)
        state = torch.load(path / f"trainer_state{suffix}.pt", weights_only=False)
        if state.get("tp_size", 1) != world:
            raise ValueError(f"checkpoint was saved with tp_size={state.get('tp_size')}, running with {world}")
        self.optimizer.load_state_dict(state["optimizer"])
        self.global_step = state["global_step"]
        self.rng.setstate(state["py_rng"])
        torch.set_rng_state(state["torch_rng"])
        self.engine.generator.set_state(state["engine_rng"])
        if self.scaler and state.get("scaler"):
            self.scaler.load_state_dict(state["scaler"])

    def evaluate(self, examples: list[dict], max_new_tokens: int | None = None,
                 verifier: Verifier | None = None, return_outputs: bool = False):
        """Greedy pass@1 mean reward. Pass a correctness-only ``verifier`` to
        report accuracy when the training reward includes shaping bonuses."""
        self.model.eval()
        prompts = [self.encode_prompt(ex) for ex in examples]
        sp = SamplingParams(temperature=0.0, max_tokens=max_new_tokens or self.cfg.max_new_tokens)
        with self.autocast():
            outs = self.engine.generate(prompts, sp)
        texts = [self._decode(o.token_ids) for o in outs]
        scores = verify_batch(verifier or self.verifier, texts, examples, self.cfg.verifier_workers)
        mean = sum(scores) / len(examples)
        return (mean, texts, scores) if return_outputs else mean
