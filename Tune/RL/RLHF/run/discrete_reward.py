"""Exact policy loss for a finite set of actions with learned rewards."""

import torch


def reward_policy_loss(
    logits: torch.Tensor,
    reference_log_probs: torch.Tensor,
    rewards: torch.Tensor,
    *,
    beta: float,
    entropy_coefficient: float = 0.0,
) -> torch.Tensor:
    """Minimize negative expected reward plus KL to the reference minus entropy.

    Each row holds the logits, normalized reference log probabilities and
    frozen rewards for the same actions in the same order. Enumerating them
    avoids sampling noise when the action space is small.
    """
    if logits.ndim != 2 or logits.shape != reference_log_probs.shape or logits.shape != rewards.shape:
        raise ValueError("Expected equally shaped [batch, actions] logits, reference log probabilities and rewards")
    if beta < 0 or entropy_coefficient < 0:
        raise ValueError("KL and entropy coefficients must be nonnegative")

    log_probs = logits.float().log_softmax(dim=-1)
    probs = log_probs.exp()
    reference = reference_log_probs.detach().float()
    reward = rewards.detach().float()
    action_cost = -reward + beta * (log_probs - reference) + entropy_coefficient * log_probs
    return (probs * action_cost).sum(dim=-1).mean()
