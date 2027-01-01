"""GRPO-family objective: group-relative advantages and a clipped
policy-gradient loss with an optional KL penalty to a reference policy.

Knobs cover the common variants:

* ``scale_by_std=False`` gives Dr. GRPO-style unscaled advantages.
* ``clip_eps_high > clip_eps`` gives DAPO "clip-higher".
* ``loss_agg="token_mean"`` (DAPO) vs ``"seq_mean"`` (original GRPO).
"""

from __future__ import annotations

import torch


def group_advantages(
    rewards: torch.Tensor, group_size: int, scale_by_std: bool = True, eps: float = 1e-4
) -> torch.Tensor:
    """rewards: ``[num_prompts * group_size]``, grouped contiguously."""
    r = rewards.view(-1, group_size).float()
    adv = r - r.mean(dim=1, keepdim=True)
    if scale_by_std:
        adv = adv / (r.std(dim=1, keepdim=True, unbiased=False) + eps)
    return adv.view(-1)


def token_logprobs(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    """Logprob of each next token: ``[B, T, V]``, ``[B, T]`` -> ``[B, T-1]``."""
    logits = logits[:, :-1].float()
    targets = input_ids[:, 1:]
    return logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)


def policy_loss(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    clip_eps: float = 0.2,
    clip_eps_high: float | None = None,
    ref_logprobs: torch.Tensor | None = None,
    kl_coef: float = 0.0,
    loss_agg: str = "token_mean",
    denominator: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """All per-token tensors are ``[B, T]``; ``advantages`` is ``[B]``.

    ``denominator`` lets gradient-accumulation micro-batches normalize by the
    *global* token count (token_mean) or sequence count (seq_mean).
    """
    mask = mask.float()
    hi = clip_eps if clip_eps_high is None else clip_eps_high
    ratio = torch.exp(logprobs - old_logprobs)
    adv = advantages.unsqueeze(1)
    pg = torch.maximum(-adv * ratio, -adv * ratio.clamp(1 - clip_eps, 1 + hi))
    per_token = pg
    kl = None
    if ref_logprobs is not None and kl_coef > 0:
        d = ref_logprobs - logprobs
        kl = torch.exp(d) - d - 1  # k3 estimator, unbiased and >= 0
        per_token = per_token + kl_coef * kl

    if loss_agg == "token_mean":
        loss = (per_token * mask).sum() / (denominator or mask.sum().clamp(min=1))
    elif loss_agg == "seq_mean":
        per_seq = (per_token * mask).sum(1) / mask.sum(1).clamp(min=1)
        loss = per_seq.sum() / (denominator or per_seq.numel())
    else:
        raise ValueError(f"unknown loss_agg {loss_agg!r}")

    with torch.no_grad():
        n = mask.sum().clamp(min=1)
        clipped = ((ratio < 1 - clip_eps) | (ratio > 1 + hi)).float()
        metrics = {
            "clip_frac": float((clipped * mask).sum() / n),
            "ratio_mean": float((ratio * mask).sum() / n),
        }
        if kl is not None:
            metrics["kl"] = float((kl * mask).sum() / n)
    return loss, metrics
