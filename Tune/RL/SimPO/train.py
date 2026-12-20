"""SimPO 用回答的平均对数概率打分，要求偏好答案领先一定幅度。"""
from math import isfinite

from torch.nn import functional as F

from Tune.RL.DPO.train import run_pairs, train_pairs


def simpo_loss(chosen, rejected, *, beta, gamma):
    """beta 缩放两个回答的分差，gamma 是希望达到的最小分差。"""
    if gamma is None or isinstance(gamma, bool) or not isfinite(gamma) or gamma < 0:
        raise ValueError("SimPO requires a finite nonnegative gamma")
    margin = beta * (chosen.float() - rejected.float()) - gamma
    return -F.logsigmoid(margin), margin


def train_simpo(config: dict, **kwargs) -> dict:
    return train_pairs(
        config, method="simpo", loss_fn=simpo_loss, use_reference=False,
        loss_options=("gamma",),
        loss_protocol="negative log sigmoid of beta * mean logp gap - gamma",
        **kwargs,
    )


def run(args) -> dict:
    return run_pairs(args, train_simpo)
