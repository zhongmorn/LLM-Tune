"""Fit a reward head from train feedback, then update a finite-action LoRA policy."""

from __future__ import annotations

from argparse import Namespace
from collections import Counter
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import time

import torch
from peft import PeftModel
from torch.nn import functional as F

from Datasets.human_preference.task import LABELS
from LLM.evaluate import adapter_hashes, sha256_file
from LLM.judge_eval import PreferenceEncoder
from LLM.prepare import load_model_and_tokenizer, read_config, seed_everything, write_json
from Tune.SL.SFT.train import (
    load_training_records,
    measure_update,
    prepare_output,
    project_path,
    snapshot_trainable,
    state_fingerprint,
)
from Tune.RL.DPO.run.pairs import build_pairs
from Tune.RL.DPO.run.scoring import ToolPairScorer
from Tune.RL.DPO.train import _save_policy
from Tune.RL.GRPO.run.grpo_judge import _batch, _policy, _prompt_batches
from Tune.RL.RLHF.run.discrete_reward import reward_policy_loss


_TOKEN = re.compile(r"[^\W_]+|[^\w\s]", re.UNICODE)
_HASH_BINS = 64
_REWARD_STEPS = 48
_DEFAULTS = {
    "max_steps": 24,
    "batch_size": 2,
    "learning_rate": 1e-5,
    "beta": 0.1,
    "entropy_coefficient": 0.0,
    "max_prompt_length": 768,
    "max_completion_length": 128,
}


def _features(prompt: str, answer: str) -> list[float]:
    """Use the same features for either answer regardless of display order."""
    tokens = _TOKEN.findall(answer.casefold())
    prompt_tokens = set(_TOKEN.findall(prompt.casefold()))
    counts = Counter(tokens)
    size = max(1, len(tokens))
    lexical = [0.0] * _HASH_BINS
    for token, count in counts.items():
        bucket = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")
        lexical[bucket % _HASH_BINS] += count / size
    return [
        0.0,
        math.log1p(size) / 10,
        len(counts) / size,
        sum(counts[t] for t in counts.keys() & prompt_tokens) / size,
        *lexical,
    ]


def _feedback_features(records, pairs):
    if pairs is not None:
        values = [
            [_features(row["prompt"], pair[key]) for key in ("chosen", "rejected")]
            for row, pair in zip(records, pairs, strict=True)
        ]
        targets = [0] * len(records)
    else:
        values = []
        targets = []
        for row in records:
            question, a, b = row["question"], row["response_a"], row["response_b"]
            left, right = _features(question, a), _features(question, b)
            tied = [1.0, *((x + y) / 2 for x, y in zip(left[1:], right[1:], strict=True))]
            values.append([left, right, tied])
            targets.append(LABELS.index(row["target"]))
    return torch.tensor(values, dtype=torch.float32), torch.tensor(targets, dtype=torch.long)


def fit_reward(features: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Fit a shared score head on choice features, then freeze its log rewards."""
    weights = torch.zeros(features.shape[-1], dtype=torch.float32, requires_grad=True)
    optimizer = torch.optim.AdamW([weights], lr=0.1, weight_decay=0.01)
    for _ in range(_REWARD_STEPS):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(features @ weights, targets)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        rewards = (features @ weights).log_softmax(dim=-1)
        loss = F.nll_loss(rewards, targets)
        if not rewards.isfinite().all():
            raise FloatingPointError("Reward fit produced non-finite scores")
        fit = {
            "fit_steps": _REWARD_STEPS,
            "train_log_loss": loss.item(),
            "train_accuracy": (rewards.argmax(-1) == targets).float().mean().item(),
            "weights": weights.tolist(),
        }
    return rewards, fit


def _settings(config, max_steps):
    values = {**_DEFAULTS, **config["rlhf"]}
    if max_steps is not None:
        values["max_steps"] = max_steps
    for name in ("max_steps", "batch_size", "max_prompt_length", "max_completion_length"):
        if type(values[name]) is not int or values[name] <= 0:
            raise ValueError(f"rlhf.{name} must be a positive integer")
    for name in ("learning_rate", "beta", "entropy_coefficient"):
        value = float(values[name])
        if not math.isfinite(value) or value < 0 or (name == "learning_rate" and value == 0):
            raise ValueError(f"Invalid rlhf.{name}: {value}")
        values[name] = value
    config["rlhf"] = values
    return Namespace(**values)


def train_rlhf(config: dict, *, data_path: Path, output: Path, adapter: Path,
               max_steps: int | None = None, limit: int | None = None,
               log_dir: Path | None = None) -> dict:
    """Continue a shared SFT checkpoint using train-only fitted rewards and fixed reference."""
    config = deepcopy(config)
    cfg = _settings(config, max_steps)
    data_path, output, adapter = map(Path, (data_path, output, adapter))
    logs = Path(log_dir) if log_dir is not None else output
    records = load_training_records(data_path, limit, config)
    source_hashes = adapter_hashes(adapter)
    adapter_sha = source_hashes.get("adapter_model.safetensors")
    if not adapter_sha:
        raise FileNotFoundError(f"Missing SFT adapter: {adapter}")
    if source_hashes != config.get("sft_adapter_files_sha256", source_hashes):
        raise ValueError("SFT adapter files differ from the experiment configuration")
    if adapter_sha != config.get("sft_adapter_sha256", adapter_sha):
        raise ValueError("SFT adapter weight hash differs from the experiment configuration")
    data_sha = sha256_file(data_path)
    if data_sha != config.get("data_sha256", {}).get("train", data_sha):
        raise ValueError("Training data differs from the experiment configuration")
    if not torch.cuda.is_available():
        raise RuntimeError("RLHF model training requires CUDA")

    human = config.get("dataset") == "human_preference"
    seed = int(config.get("seed", 42))
    pairs = None if human else build_pairs(records, config, seed)
    features, targets = _feedback_features(records, pairs)
    rewards, reward_fit = fit_reward(features, targets)
    prepare_output(output)
    logs.mkdir(parents=True, exist_ok=True)
    write_json(logs / "reward_fit.json", reward_fit)
    summary_path = output / "run_summary.json"
    summary = {
        "stage": "preference_rlhf" if human else "rlhf",
        "status": "running",
        "config": config,
        "output": str(output),
        "data_path": str(data_path),
        "data_sha256": data_sha,
        "training_rows": len(records),
        "sft_adapter": str(adapter),
        "sft_adapter_files_sha256": source_hashes,
        "feedback_source": "human votes" if human else "programmatic task-verifier pairs",
        "action_space": list(LABELS) if human else "two fixed, verifier-checked tool completions per prompt",
        "reward_protocol": "frozen log-probabilities from a shared linear choice head fitted on train feedback",
        "reference_protocol": "cached SFT log-probabilities on scheduled choices before any policy updates",
        "reward_fit_sha256": sha256_file(logs / "reward_fit.json"),
    }
    write_json(summary_path, summary)
    try:
        seed_everything(seed)
        model, tokenizer = load_model_and_tokenizer(config, adapter=adapter, trainable=True)
        if not isinstance(model, PeftModel):
            raise TypeError("RLHF must continue a trainable SFT LoRA adapter")
        model.eval()
        before = snapshot_trainable(model)
        if not before:
            raise ValueError("SFT adapter has no trainable parameters")
        summary["reference_policy_sha256"] = state_fingerprint(before)
        source_summary = adapter / "run_summary.json"
        if source_summary.is_file():
            expected = json.loads(source_summary.read_text(encoding="utf-8")).get("update", {}).get("after_sha256")
            if expected is not None and summary["reference_policy_sha256"] != expected:
                raise ValueError("Loaded LoRA parameters do not match the recorded SFT update")

        device = next(model.parameters()).device
        if human:
            encoder = PreferenceEncoder(tokenizer, config)
            label_ids = torch.tensor(encoder.label_ids, device=device)

            def score(indices):
                inputs, mask, positions, _ = _batch(encoder, [records[i] for i in indices], device)
                return _policy(model, inputs, mask, positions, label_ids)
        else:
            scorer = ToolPairScorer(model, tokenizer, config, cfg)

            def score(indices):
                logps = torch.stack(scorer([pairs[i] for i in indices]), dim=-1)
                return logps.float().log_softmax(dim=-1)

        batches = _prompt_batches(list(range(len(records))), cfg.batch_size, seed)
        schedule = [next(batches) for _ in range(cfg.max_steps)]
        reference = torch.empty_like(rewards)
        used = sorted({index for batch in schedule for index in batch})
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate, weight_decay=0)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        with torch.no_grad():
            for start in range(0, len(used), cfg.batch_size):
                indices = used[start:start + cfg.batch_size]
                reference[indices] = score(indices).cpu()
        history = []
        for step, indices in enumerate(schedule, 1):
            optimizer.zero_grad(set_to_none=True)
            policy = score(indices)
            feedback = rewards[indices].to(device)
            loss = reward_policy_loss(policy, reference[indices].to(device), feedback,
                                      beta=cfg.beta, entropy_coefficient=cfg.entropy_coefficient)
            if not loss.isfinite():
                raise FloatingPointError("RLHF produced a non-finite loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            history.append({
                "step": step,
                "loss": loss.item(),
                "reward": (policy.detach().exp() * feedback).sum(dim=-1).mean().item(),
                "grad_norm": grad_norm.item(),
            })
            if step in (1, cfg.max_steps) or step % 16 == 0:
                print(f"[RLHF] {step}/{cfg.max_steps} loss={loss.item():.5f}", flush=True)

        torch.cuda.synchronize(device)
        update = measure_update(model, before)
        if not update["finite_parameters"]:
            raise FloatingPointError("RLHF produced non-finite adapter parameters")
        _save_policy(output, model, tokenizer, config)
        write_json(logs / "train_log.json", history)
        summary.update(
            status="completed" if update["nonzero_update"] else "completed_no_update",
            optimizer_steps=len(history),
            reference_rows=len(used),
            training_seconds=time.perf_counter() - started,
            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30,
            update=update,
        )
        write_json(summary_path, summary)
        return summary
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(summary_path, summary)
        raise


def run(args: Namespace) -> dict:
    log_dir = getattr(args, "log_dir", None)
    return train_rlhf(
        read_config(project_path(args.config)),
        data_path=project_path(args.data),
        output=project_path(args.output),
        adapter=project_path(args.sft_adapter),
        max_steps=getattr(args, "max_steps", None),
        limit=getattr(args, "limit", None),
        log_dir=project_path(log_dir) if log_dir is not None else None,
    )
