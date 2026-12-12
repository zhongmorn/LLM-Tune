"""Train a discrete SAC policy for a single scored decision per prompt."""

from argparse import Namespace
from copy import deepcopy
import json
from pathlib import Path
import math
import time

import torch

from Datasets.human_preference.task import LABELS
from LLM.evaluate import adapter_hashes, sha256_file
from LLM.judge_eval import PreferenceEncoder
from LLM.prepare import load_model_and_tokenizer, read_config, seed_everything, write_json
from Tune.RL.DPO.run.pairs import build_pairs
from Tune.RL.DPO.run.scoring import ToolPairScorer
from Tune.RL.DPO.train import _save_policy
from Tune.RL.GRPO.run.grpo_judge import _batch, _policy, _prompt_batches
from Tune.RL.RLHF.train import _feedback_features, _features
from Tune.SL.SFT.train import (
    load_training_records,
    measure_update,
    prepare_output,
    project_path,
    snapshot_trainable,
    state_fingerprint,
)
from .run.update import TwinCritic, actor_loss, critic_loss


def train_sac(config: dict, *, data_path: Path, output: Path, adapter: Path,
              log_dir: Path | None = None, limit: int | None = None) -> dict:
    config = deepcopy(config)
    human = config["dataset"] == "human_preference"
    key = "preference_sac" if human else "sac"
    cfg = Namespace(**config[key])
    for name in ("max_steps", "batch_size", "critic_updates", "max_prompt_length", "max_completion_length"):
        value = getattr(cfg, name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{key}.{name} must be a positive integer")
    for name in ("learning_rate", "critic_lr", "alpha"):
        value = getattr(cfg, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key}.{name} must be positive and finite")
    data_sha = sha256_file(data_path)
    if data_sha != config.get("data_sha256", {}).get("train", data_sha):
        raise ValueError("SAC training set differs from the recorded data")
    hashes = adapter_hashes(adapter)
    weight_sha = hashes.get("adapter_model.safetensors")
    if not weight_sha:
        raise FileNotFoundError(f"Missing source LoRA adapter: {adapter}")
    if (hashes != config.get("sft_adapter_files_sha256", hashes)
            or weight_sha != config.get("sft_adapter_sha256", weight_sha)):
        raise ValueError("SAC source adapter does not match the recorded hashes")
    if not torch.cuda.is_available():
        raise RuntimeError("SAC LoRA training requires CUDA")

    records = load_training_records(data_path, limit, config)
    seed = config.get("seed", 42)
    pairs = None if human else build_pairs(records, config, seed)
    feedback, targets = _feedback_features(records, pairs)
    prompt_features = torch.tensor([_features("", row["prompt"]) for row in records])
    features = torch.cat((feedback, prompt_features[:, None, :].expand_as(feedback)), dim=-1)
    # In a one-step task all verified transitions are terminal. A finite replay
    # buffer can store every action for each training prompt with its 0/1 reward.
    rewards = torch.nn.functional.one_hot(targets, feedback.size(1)).float()
    prepare_output(output)
    logs = log_dir if log_dir is not None else output
    logs.mkdir(parents=True, exist_ok=True)
    summary = dict(
        stage="preference_sac" if human else "sac", status="running", config=config,
        data_path=str(data_path), data_sha256=data_sha, training_rows=len(records),
        source_adapter=str(adapter), source_adapter_files_sha256=hashes,
        action_space=list(LABELS) if human else "two verified train calls: reference and deterministic corruption",
        replay_transitions=rewards.numel(), reward_protocol="terminal 0/1 verifier feedback, full-action offline replay",
        critic_target="immediate reward; no next state",
    )
    summary_path = output / "run_summary.json"
    write_json(summary_path, summary)
    try:
        seed_everything(seed)
        model, tokenizer = load_model_and_tokenizer(config, adapter=adapter, trainable=True)
        model.eval()
        before = snapshot_trainable(model)
        if not before:
            raise ValueError("Source adapter has no trainable parameters")
        source_summary = adapter / "run_summary.json"
        expected = (json.loads(source_summary.read_bytes()).get("update", {}).get("after_sha256")
                    if source_summary.is_file() else None)
        summary["initial_policy_sha256"] = state_fingerprint(before)
        if expected and summary["initial_policy_sha256"] != expected:
            raise ValueError("Loaded LoRA differs from the source training fingerprint")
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
                return torch.stack(scorer([pairs[i] for i in indices]), dim=-1)

        features, rewards = features.to(device), rewards.to(device)
        critics = TwinCritic(features.size(-1)).to(device)
        critic_optimizer = torch.optim.AdamW(critics.parameters(), lr=cfg.critic_lr, weight_decay=0)
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=cfg.learning_rate, weight_decay=0)
        critic_batches = _prompt_batches(list(range(len(records))), 32, seed + 1)
        actor_batches = _prompt_batches(list(range(len(records))), cfg.batch_size, seed)
        microbatch = 1 if config["model"].get("load_in_4bit") else cfg.batch_size
        history = []
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        for step in range(1, cfg.max_steps + 1):
            for _ in range(cfg.critic_updates):
                replay = next(critic_batches)
                critic_optimizer.zero_grad(set_to_none=True)
                losses = critic_loss(*critics(features[replay]), rewards[replay])
                losses.backward()
                critic_optimizer.step()

            indices = next(actor_batches)
            optimizer.zero_grad(set_to_none=True)
            policy_loss = entropy = mean_reward = 0.0
            for offset in range(0, len(indices), microbatch):
                batch = indices[offset:offset + microbatch]
                logits = score(batch)
                fraction = len(batch) / len(indices)
                with torch.no_grad():
                    q1, q2 = critics(features[batch])
                    logps = logits.float().log_softmax(dim=-1)
                    probs = logps.exp()
                    entropy += fraction * (-(probs * logps).sum(dim=-1).mean()).item()
                    mean_reward += fraction * (probs * rewards[batch]).sum(dim=-1).mean().item()
                loss = actor_loss(logits, q1, q2, cfg.alpha)
                if not loss.isfinite() or not losses.isfinite():
                    raise FloatingPointError("Non-finite SAC loss")
                (fraction * loss).backward()
                policy_loss += fraction * loss.item()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            history.append({"step": step, "loss": policy_loss, "critic_loss": losses.item(),
                            "entropy": entropy, "reward": mean_reward, "grad_norm": grad_norm.item()})
            if step == 1 or step == cfg.max_steps or step % 16 == 0:
                print(f"[SAC] {step}/{cfg.max_steps} reward={mean_reward:.4f} critic={losses.item():.4f}", flush=True)
        torch.cuda.synchronize(device)
        update = measure_update(model, before)
        if not update["finite_parameters"]:
            raise FloatingPointError("SAC produced non-finite LoRA parameters")
        _save_policy(output, model, tokenizer, config)
        write_json(logs / "train_log.json", history)
        summary.update(
            status="completed" if update["nonzero_update"] else "completed_no_update",
            optimizer_steps=len(history), critic_steps=len(history) * cfg.critic_updates,
            training_seconds=time.perf_counter() - started,
            peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30, update=update,
        )
        write_json(summary_path, summary)
        return summary
    except Exception as error:
        summary.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(summary_path, summary)
        raise


def run(args: Namespace) -> dict:
    log_dir = getattr(args, "log_dir", None)
    return train_sac(read_config(project_path(args.config)), data_path=project_path(args.data),
                     output=project_path(args.output), adapter=project_path(args.sft_adapter),
                     limit=getattr(args, "limit", None),
                     log_dir=project_path(log_dir) if log_dir is not None else None)
