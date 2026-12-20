"""ORPO 同时学习偏好答案，并提高它相对另一份答案的胜算。"""
import torch
from torch.nn import functional as F

from Tune.RL.DPO.train import run_pairs, train_pairs


def _log_odds(logp):
    # log(p / (1 - p))。用 expm1 保留 p 接近 1 时的精度，并处理 BF16 舍入到 1 的情况。
    return logp - (-torch.expm1(logp)).clamp_min(torch.finfo(logp.dtype).eps).log()


def orpo_loss(chosen, rejected, *, beta):
    """第一项学习偏好答案，beta 控制第二项的偏好惩罚。"""
    chosen, rejected = chosen.float(), rejected.float()
    margin = _log_odds(chosen) - _log_odds(rejected)
    return -chosen - beta * F.logsigmoid(margin), margin


def train_orpo(config: dict, **kwargs) -> dict:
    return train_pairs(
        config, method="orpo", loss_fn=orpo_loss, use_reference=False,
        loss_protocol="chosen per-answer NLL + beta * negative log sigmoid of log odds gap",
        **kwargs,
    )


def run(args) -> dict:
    return run_pairs(args, train_orpo)
