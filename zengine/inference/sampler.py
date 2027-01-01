"""Batched token sampling: greedy, temperature, top-k and top-p, returning
the logprob of each chosen token under the distribution actually sampled."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch


@dataclass
class SamplingParams:
    temperature: float = 1.0  # 0 -> greedy
    top_p: float = 1.0
    top_k: int = 0  # 0 -> disabled
    max_tokens: int = 256
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False
    repetition_penalty: float = 1.0  # HF/CTRL semantics over prompt + output tokens
    min_p: float = 0.0  # drop tokens with prob < min_p * max_prob

    @classmethod
    def from_generation_config(cls, path: str | Path, **overrides) -> "SamplingParams":
        """The model author's recommended sampling settings from
        ``generation_config.json`` (directory or file), plus overrides."""
        path = Path(path)
        path = path / "generation_config.json" if path.is_dir() else path
        gc = json.loads(path.read_text()) if path.exists() else {}
        kw: dict = {}
        if gc.get("do_sample", False):
            for k in ("temperature", "top_p", "top_k", "min_p"):
                if gc.get(k) is not None:
                    kw[k] = gc[k]
        else:
            kw["temperature"] = 0.0
        if gc.get("repetition_penalty") is not None:
            kw["repetition_penalty"] = gc["repetition_penalty"]
        if gc.get("max_new_tokens") is not None:
            kw["max_tokens"] = gc["max_new_tokens"]
        kw.update(overrides)
        return cls(**kw)


def apply_repetition_penalty(logits: torch.Tensor, histories: list[list[int]], penalties: list[float]) -> torch.Tensor:
    """Divide positive / multiply negative logits of already-seen tokens."""
    for i, (hist, pen) in enumerate(zip(histories, penalties)):
        if pen == 1.0 or not hist:
            continue
        idx = torch.tensor(sorted(set(hist)), device=logits.device)
        row = logits[i, idx]
        logits[i, idx] = torch.where(row > 0, row / pen, row * pen)
    return logits


def sample(
    logits: torch.Tensor,
    params: list[SamplingParams],
    generator: torch.Generator | None = None,
    histories: list[list[int]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """logits: ``[B, V]``; ``histories`` are the token ids seen so far per row
    (needed only for repetition penalty). Returns ``(token_ids, logprobs)``."""
    logits = logits.float()
    b, v = logits.shape
    if histories is not None and any(p.repetition_penalty != 1.0 for p in params):
        logits = apply_repetition_penalty(logits.clone(), histories, [p.repetition_penalty for p in params])
    dev = logits.device
    temps = torch.tensor([p.temperature for p in params], device=dev)
    greedy = temps <= 0
    scaled = logits / torch.where(greedy, torch.ones_like(temps), temps).unsqueeze(1)

    top_k = torch.tensor([p.top_k if 0 < p.top_k < v else v for p in params], device=dev)
    top_p = torch.tensor([p.top_p for p in params], device=dev)
    min_p = torch.tensor([p.min_p for p in params], device=dev)
    if (min_p > 0).any():
        probs = scaled.softmax(-1)
        keep = probs >= min_p.unsqueeze(1) * probs.max(-1, keepdim=True).values
        scaled = scaled.masked_fill(~keep, float("-inf"))
    if (top_k < v).any() or (top_p < 1.0).any():
        sorted_logits, idx = scaled.sort(dim=-1, descending=True)
        ranks = torch.arange(v, device=dev).expand(b, v)
        remove = ranks >= top_k.unsqueeze(1)
        probs = sorted_logits.softmax(-1)
        # Drop a token once the mass *before* it already exceeds top_p.
        remove |= (probs.cumsum(-1) - probs) > top_p.unsqueeze(1)
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.full_like(scaled, float("-inf")).scatter(1, idx, sorted_logits)

    logprobs = scaled.log_softmax(-1)
    if generator is not None and generator.device != logprobs.device:
        sampled = torch.multinomial(logprobs.exp().cpu(), 1, generator=generator).squeeze(1).to(dev)
    else:
        sampled = torch.multinomial(logprobs.exp(), 1, generator=generator).squeeze(1)
    tokens = torch.where(greedy, scaled.argmax(-1), sampled)
    return tokens, logprobs.gather(1, tokens.unsqueeze(1)).squeeze(1)
