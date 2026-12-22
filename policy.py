"""Differentiable, outcome-based policy objectives for grouped completions."""

from collections.abc import Iterable
from typing import NamedTuple

import torch
from torch import Tensor

METHODS = ("GRPO", "Dr. GRPO", "DAPO", "GSPO", "CISPO", "GDPO")
DTYPE = torch.float64


def standardize(values: Tensor, dim: int | None) -> Tensor:
    """Use population deviation. A constant set has no relative signal."""
    centered = values - values.mean(dim=dim, keepdim=True)
    scale = centered.square().mean(dim=dim, keepdim=True).sqrt()
    return centered / torch.where(scale == 0, 1.0, scale)


def advantages(method: str, rewards: Tensor) -> Tensor:
    """[prompt, reply, reward channel] -> [prompt, reply]."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    if rewards.ndim != 3 or min(rewards.shape) == 0 or not rewards.isfinite().all():
        raise ValueError("Supply finite rewards for each prompt, reply and channel")
    scores = rewards.detach().to(dtype=DTYPE)
    if method == "GDPO":
        by_channel = standardize(scores, dim=1)
        return standardize(by_channel.sum(-1), dim=None)
    totals = scores.sum(-1)
    if method == "Dr. GRPO":
        return totals - totals.mean(dim=1, keepdim=True)
    return standardize(totals, dim=1)


def refill(candidates: Iterable[Tensor], count: int) -> list[int]:
    """Indexes of the first count mixed groups from a stream of binary outcomes."""
    if count < 1:
        raise ValueError("Batch size must be positive")
    chosen = []
    for index, group in enumerate(candidates):
        if group.ndim != 1 or group.numel() == 0 or not ((group == 0) | (group == 1)).all():
            raise ValueError("Expected a vector of binary outcomes")
        if group.min() != group.max():
            chosen.append(index)
            if len(chosen) == count:
                return chosen
    raise ValueError(f"Only {len(chosen)} of {count} mixed groups available")


def objective(method: str, current: Tensor, old: Tensor, valid: Tensor,
              advantage: Tensor, *, budget: int = 8) -> Tensor:
    """Scalar to maximize. Log probabilities and boolean mask use [prompt, reply, token]."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}")
    if (current.ndim != 3 or not current.numel() or current.shape != old.shape
            or current.shape != valid.shape or valid.dtype != torch.bool
            or current.shape[:2] != advantage.shape):
        raise ValueError("Mismatched log probabilities, masks or advantages")
    lengths = valid.sum(-1)
    if (lengths == 0).any() or not advantage.isfinite().all():
        raise ValueError("Each reply needs a token and finite advantage")
    for logp in (current, old):
        if not logp[valid].isfinite().all() or (logp[valid] > 0).any():
            raise ValueError("Valid token log probabilities must be finite and nonpositive")
    current = current.masked_fill(~valid, 0)
    log_ratio = current - old.detach().masked_fill(~valid, 0)
    signal = advantage.detach().unsqueeze(-1)
    if method == "GSPO":
        log_ratio = log_ratio.sum(-1, keepdim=True) / lengths.unsqueeze(-1)
    ratio = log_ratio.exp()
    if not ratio.isfinite().all():
        raise ValueError("Ratio overflow. Use closer policies.")
    clipped = ratio.clamp(0.8, 1.28 if method == "DAPO" else 1.2)
    if method == "CISPO":
        return (clipped.detach() * signal * current).sum() / lengths.sum()
    gain = torch.minimum(ratio * signal, clipped * signal)
    if method == "GSPO":
        return gain.mean()
    per_reply = (gain * valid).sum(-1)
    if method == "DAPO":
        return per_reply.sum() / lengths.sum()
    if method == "Dr. GRPO":
        if budget < lengths.max():
            raise ValueError("Reply exceeds fixed budget")
        return (per_reply / budget).mean()
    return (per_reply / lengths).mean()


class Trace(NamedTuple):
    paris: list[float]
    groups_drawn: int
    groups_used: int


def train(method: str, seed: int = 42, rounds: int = 12) -> Trace:
    """Optimize one CPU softmax policy over three cities with fresh rollouts."""
    rng = torch.Generator().manual_seed(seed)
    logits = torch.zeros(3, dtype=DTYPE, requires_grad=True)
    history = [1 / 3]
    drawn = used = 0
    for _ in range(rounds):
        old = logits.detach().log_softmax(0)
        groups = []
        for _ in range(512):
            drawn += 1
            actions = torch.multinomial(old.exp(), 4, replacement=True, generator=rng)
            if method == "DAPO" and (actions == 0).unique().numel() == 1:
                continue
            groups.append(actions)
            if len(groups) == 8:
                break
        if len(groups) < 8:
            raise RuntimeError("Could not fill batch within 512 draws")
        used += len(groups)
        ids = torch.stack(groups).unsqueeze(-1)
        # Action 0 is Paris. The other two actions are Lyon and Rome.
        reward = (ids == 0).to(DTYPE)
        signal = advantages(method, reward)
        for _ in range(2):
            value = objective(method, logits.log_softmax(0)[ids], old[ids],
                              torch.ones_like(ids, dtype=torch.bool), signal)
            (gradient,) = torch.autograd.grad(value, logits)
            with torch.no_grad():
                logits.add_(gradient, alpha=0.22)
        history.append(logits.softmax(0)[0].item())
    return Trace(history, drawn, used)
