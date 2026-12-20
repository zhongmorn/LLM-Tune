"""IPO 让两份答案的分差相对训练开始时增加到指定目标。"""
from Tune.RL.DPO.train import run_pairs, train_pairs


def ipo_loss(chosen, rejected, reference_chosen, reference_rejected, *, beta):
    """参考分数保持不变。分差增幅高于或低于 1/(2β) 都有惩罚。"""
    gap = chosen.float() - rejected.float()
    initial_gap = reference_chosen.detach().float() - reference_rejected.detach().float()
    margin = gap - initial_gap
    return (margin - 1 / (2 * beta)).square(), margin


def train_ipo(config: dict, **kwargs) -> dict:
    return train_pairs(
        config, method="ipo", loss_fn=ipo_loss, use_reference=True,
        loss_protocol="squared deviation of reference-corrected mean logp gap from 1/(2*beta)",
        **kwargs,
    )


def run(args) -> dict:
    return run_pairs(args, train_ipo)
