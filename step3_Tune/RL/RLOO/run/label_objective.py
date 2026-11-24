"""REINFORCE leave-one-out for the A, B, and tie judge labels."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def rloo_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ref_logp: torch.Tensor,
    *,
    beta: float = 0.02,
    group_size: int = 8,
) -> torch.Tensor:
    """Return an FP32 mean policy-gradient loss and exact KL penalty.

    Logits and frozen reference log probabilities have shape (batch, 3) in
    A, B, tie order. Each prompt gets group_size independent samples from the
    current policy. A sample earns 1 for its gold label and 0 otherwise. Its
    baseline is the mean reward of the other samples for that prompt. Beta
    weights the analytical KL from the current policy to the reference.
    """
    if type(group_size) is not int or group_size < 2:
        raise ValueError("group_size must be an integer of at least 2")
    if isinstance(beta, bool) or not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    if (
        logits.ndim != 2 or logits.shape[1] != 3 or logits.shape[0] == 0
        or targets.shape != logits.shape[:1]
    ):
        raise ValueError("Expected nonempty logits of shape (batch, 3) and targets of shape (batch,)")
    if ref_logp.shape != logits.shape:
        raise ValueError("RLOO requires reference log probabilities of shape (batch, 3)")

    policy_logp = logits.float().log_softmax(dim=-1)
    with torch.no_grad():
        samples = torch.multinomial(policy_logp.exp(), group_size, replacement=True)
        rewards = (samples == targets.unsqueeze(1)).float()
        baseline = (rewards.sum(dim=1, keepdim=True) - rewards) / (group_size - 1)
        advantages = rewards - baseline

    policy_loss = -(advantages * policy_logp.gather(1, samples)).mean()
    kl = F.kl_div(ref_logp.detach().float(), policy_logp, reduction="batchmean", log_target=True)
    return policy_loss + beta * kl
