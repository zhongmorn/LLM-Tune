"""离散动作 SAC 的双 Q 网络和单步训练损失。"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TwinCritic(nn.Module):
    """对每个状态—动作特征分别估计两个 Q 值。"""

    def __init__(self, input_size: int, hidden_size: int = 128) -> None:
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(input_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, 1))
        self.q2 = nn.Sequential(nn.Linear(input_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, 1))

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        features = features.detach().float()
        return self.q1(features).squeeze(-1).float(), self.q2(features).squeeze(-1).float()


def actor_loss(logits: Tensor, q1: Tensor, q2: Tensor, alpha: float, mask: Tensor | None = None) -> Tensor:
    """精确求和 Eπ[α log π − min(Q1, Q2)]，策略梯度不进入价值网络。"""
    if logits.ndim != 2 or q1.shape != logits.shape or q2.shape != logits.shape:
        raise ValueError("logits and Q values must have the same [batch, actions] shape")
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be finite and nonnegative")
    scores = logits.float()
    q = torch.minimum(q1.detach().float(), q2.detach().float())
    if mask is not None:
        if mask.shape != logits.shape or mask.dtype != torch.bool:
            raise ValueError("mask must be boolean with the same shape as logits")
        if not bool(mask.any(dim=-1).all()):
            raise ValueError("each prompt needs at least one valid action")
        scores = scores.masked_fill(~mask, -torch.inf)
        q = q.masked_fill(~mask, 0)
    log_prob = F.log_softmax(scores, dim=-1)
    prob = log_prob.exp()
    if mask is not None:
        log_prob = log_prob.masked_fill(~mask, 0)
    return (prob * (alpha * log_prob - q)).sum(dim=-1).mean()


def critic_loss(q1: Tensor, q2: Tensor, rewards: Tensor, actions: Tensor | None = None) -> Tensor:
    """每题选一次动作就结束，两个 Q 网络均回归该动作的实际奖励。"""
    if actions is not None:
        index = actions.unsqueeze(-1)
        q1 = q1.gather(-1, index).squeeze(-1)
        q2 = q2.gather(-1, index).squeeze(-1)
    if q1.shape != rewards.shape or q2.shape != rewards.shape:
        raise ValueError("selected Q values and rewards must have identical shapes")
    target = rewards.detach().float()
    return F.mse_loss(q1.float(), target) + F.mse_loss(q2.float(), target)
