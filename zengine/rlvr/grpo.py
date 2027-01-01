"""GRPO-family objective: group-relative advantages and a clipped
policy-gradient loss with an optional KL penalty to a reference policy.

Knobs cover the common variants:

* ``scale_by_std=False`` gives Dr. GRPO-style unscaled advantages.
* ``clip_eps_high > clip_eps`` gives DAPO "clip-higher".
* ``loss_agg="token_mean"`` (DAPO) vs ``"seq_mean"`` (original GRPO).
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint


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


def _chunk_logprobs(head, h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    logits = head(h).float()
    return logits.gather(-1, t.unsqueeze(-1)).squeeze(-1) - logits.logsumexp(-1)


def chunked_token_logprobs(
    model, input_ids: torch.Tensor, mask: torch.Tensor | None = None, chunk_size: int = 1024
) -> torch.Tensor:
    """Memory-efficient :func:`token_logprobs`: ``[B, T]`` -> ``[B, T-1]``.

    The ``[B, T, vocab]`` logits tensor is never materialized. The LM head
    runs on ``chunk_size`` positions at a time, and under autograd each chunk
    is recomputed in backward instead of stored, so peak memory is
    ``O(chunk_size * vocab)`` instead of ``O(B * T * vocab)``. With ``mask``
    (``[B, T-1]``), only positions that carry loss are computed; the others
    are returned as 0.
    """
    hidden = model.forward_hidden(input_ids)[:, :-1]
    targets = input_ids[:, 1:]
    b, t, d = hidden.shape
    flat_h, flat_t = hidden.reshape(-1, d), targets.reshape(-1)
    if mask is not None:
        idx = mask.reshape(-1).nonzero().squeeze(-1)
        flat_h, flat_t = flat_h.index_select(0, idx), flat_t.index_select(0, idx)
    use_ckpt = torch.is_grad_enabled() and flat_h.requires_grad
    parts = []
    for i in range(0, flat_h.shape[0], chunk_size):
        h, tt = flat_h[i : i + chunk_size], flat_t[i : i + chunk_size]
        if use_ckpt:
            parts.append(checkpoint(_chunk_logprobs, model.lm_head, h, tt, use_reentrant=False))
        else:
            parts.append(_chunk_logprobs(model.lm_head, h, tt))
    lp = torch.cat(parts) if parts else flat_h.new_zeros(0, dtype=torch.float32)
    if mask is None:
        return lp.view(b, t)
    out = torch.zeros(b * t, dtype=lp.dtype, device=lp.device)
    return out.index_put((idx,), lp).view(b, t)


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
