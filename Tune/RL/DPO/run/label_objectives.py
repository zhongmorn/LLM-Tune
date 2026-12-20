"""Pairwise preference objectives over the A, B, and tie judge labels."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

from Tune.RL.IPO.train import ipo_loss
from Tune.RL.ORPO.train import orpo_loss
from Tune.RL.SimPO.train import simpo_loss
from .core import dpo_loss


def preference_loss(
    method: str,
    logits: torch.Tensor,
    targets: torch.Tensor,
    ref_logp: torch.Tensor | None = None,
    *,
    beta: float = 0.1,
    margin: float = 0.5,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Average the two gold-versus-alternative pair losses per prompt in FP32.

    Logits have shape (batch, 3) in A, B, tie order. Targets are long label
    indices. DPO and IPO use frozen reference log probabilities of the same
    shape as logits. DPO weights the reversed preference by label_smoothing
    in [0, 0.5]. IPO fits the reference-corrected gap to 1 / (2 * beta).
    SimPO uses a reference-free, beta-scaled log-probability gap with target
    margin gamma (the margin parameter). ORPO uses the normalized A/B/C
    probabilities for the chosen-label NLL and log odds. Labels are one token.
    """
    if method not in ("dpo", "ipo", "simpo", "orpo"):
        raise ValueError(f"Unknown label preference method: {method!r}")
    if isinstance(beta, bool) or not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")
    if (
        logits.ndim != 2 or logits.shape[1] != 3 or logits.shape[0] == 0
        or targets.shape != logits.shape[:1]
    ):
        raise ValueError("Expected nonempty logits of shape (batch, 3) and targets of shape (batch,)")

    gold = targets.unsqueeze(1)
    other_label_offsets = torch.arange(1, 3, device=targets.device)
    alternatives = (gold + other_label_offsets) % 3
    policy = logits.float()
    if method == "orpo":
        policy = policy.log_softmax(dim=-1)
    # The common log-softmax normalizer cancels in each label log-probability gap.
    chosen = policy.gather(1, gold)
    rejected = policy.gather(1, alternatives)

    if method == "simpo":
        losses, _ = simpo_loss(chosen, rejected, beta=beta, gamma=margin)
        return losses.mean()
    if method == "orpo":
        losses, _ = orpo_loss(chosen, rejected, beta=beta)
        return losses.mean()

    if ref_logp is None or ref_logp.shape != logits.shape:
        raise ValueError(f"{method.upper()} requires reference log probabilities of shape (batch, 3)")
    reference = ref_logp.detach().float()
    ref_chosen = reference.gather(1, gold)
    ref_rejected = reference.gather(1, alternatives)

    if method == "ipo":
        losses, _ = ipo_loss(chosen, rejected, ref_chosen, ref_rejected, beta=beta)
        return losses.mean()

    if isinstance(label_smoothing, bool) or not 0 <= label_smoothing <= 0.5:
        raise ValueError("DPO label_smoothing must be in [0, 0.5]")
    losses, scaled_gap = dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta)
    if label_smoothing:
        losses = (1 - label_smoothing) * losses - label_smoothing * F.logsigmoid(-scaled_gap)
    return losses.mean()
