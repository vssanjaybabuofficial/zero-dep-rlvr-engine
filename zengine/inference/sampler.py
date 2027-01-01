"""Batched token sampling: greedy, temperature, top-k and top-p, returning
the logprob of each chosen token under the distribution actually sampled."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class SamplingParams:
    temperature: float = 1.0  # 0 -> greedy
    top_p: float = 1.0
    top_k: int = 0  # 0 -> disabled
    max_tokens: int = 256
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False


def sample(
    logits: torch.Tensor, params: list[SamplingParams], generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """logits: ``[B, V]``. Returns ``(token_ids [B], logprobs [B])``."""
    logits = logits.float()
    b, v = logits.shape
    dev = logits.device
    temps = torch.tensor([p.temperature for p in params], device=dev)
    greedy = temps <= 0
    scaled = logits / torch.where(greedy, torch.ones_like(temps), temps).unsqueeze(1)

    top_k = torch.tensor([p.top_k if 0 < p.top_k < v else v for p in params], device=dev)
    top_p = torch.tensor([p.top_p for p in params], device=dev)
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
