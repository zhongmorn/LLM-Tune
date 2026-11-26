"""Train a Qwen3-4B NF4 LoRA on the Arena A/B/tie labels."""
import argparse
import hashlib
from itertools import islice
import json
import math
from pathlib import Path
import random
import sys
import time

import bitsandbytes as bnb
import torch
import torch.nn.functional as F
from peft import (
    LoraConfig, get_peft_model, get_peft_model_state_dict,
    prepare_model_for_kbit_training, set_peft_model_state_dict,
)
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT.parents[1]))

from Datasets.human_preference.task import LABELS, load_records
from LLM.evaluate import sha256_file
from LLM.judge_eval import PreferenceEncoder, swap_responses
from LLM.prepare import ROOT, seed_everything, validate_tokenizer, write_json

DATA = PROJECT / "data/qwen3-4b-sft"
RESULTS = PROJECT / "results/qwen3-4b-sft"
FROZEN = DATA / "frozen"
POOL = DATA / "train_pool.jsonl"
VAL = FROZEN / "val.jsonl"
HOLDOUT = FROZEN / "holdout_inputs.jsonl"
DEVICE = torch.device("cuda:0")
SEED = 42
CONTEXT = 1024
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"

def load_policy(weights, checkpointing):
    identity = json.loads((weights / "model_info.json").read_text(encoding="utf-8"))
    if identity["repository"] != "Qwen/Qwen3-4B" or identity["revision"] != REVISION:
        raise ValueError(f"Expected Qwen/Qwen3-4B at {REVISION}")
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    validate_tokenizer(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        weights, local_files_only=True, torch_dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        device_map={"": 0}, attn_implementation="sdpa",
    )
    layers = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
    if not model.is_loaded_in_4bit or not layers or any(
        m.weight.device != DEVICE or m.weight.dtype != torch.uint8
        or m.weight.quant_state.quant_type != "nf4" for m in layers
    ):
        raise ValueError("Backbone linear layers must have packed NF4 weights on the 5080")
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    # PEFT promotes frozen embeddings to FP32. Keep the tied matrix in BF16.
    input_weight = model.get_input_embeddings().weight
    output_weight = model.get_output_embeddings().weight
    if input_weight is not output_weight:
        raise ValueError("Expected shared embedding and output weights for Qwen3-4B")
    with torch.no_grad():
        input_weight.data = input_weight.data.to(torch.bfloat16)
    lora = LoraConfig(
        task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    adapter_config = model.peft_config["default"]
    adapter_config.base_model_name_or_path = identity["repository"]
    adapter_config.revision = identity["revision"]
    cfg = {
        "dataset": "human_preference",
        "model": {"prompt_mode": "system", "chat_template_kwargs": {"enable_thinking": False}},
        "preference": {"max_length": CONTEXT},
    }
    encoder = PreferenceEncoder(tokenizer, cfg)
    params = [p for p in model.parameters() if p.requires_grad]
    summary = {
        "model": identity, "load_in_4bit": True, "quant_type": "nf4", "compute_dtype": "bfloat16",
        "double_quant": True, "nf4_linears": len(layers), "max_length": CONTEXT,
        "gradient_checkpointing": checkpointing, "label_ids": dict(zip(LABELS, encoder.label_ids)),
        "lora_rank": 16, "lora_alpha": 32, "lora_target_modules": sorted(lora.target_modules),
        "trainable_params": sum(p.numel() for p in params),
        "torch": torch.__version__, "bitsandbytes": bnb.__version__,
        "gpu": torch.cuda.get_device_name(DEVICE), "seed": SEED,
        "objective": "cross entropy over A/B/C logits at the answer boundary",
    }
    return model, encoder, params, summary

def encode(encoder, row):
    ids, truncated = encoder.encode_prompt(row)
    return ids, truncated, LABELS.index(row["target"]) if "target" in row else None

def forward(model, encoder, label_ids, examples, pad_to=None):
    width = pad_to or max(len(item[0]) for item in examples)
    sequences = [item[0] for item in examples]
    padding = [width - len(ids) for ids in sequences]
    inputs = torch.tensor(
        [[encoder.tokenizer.pad_token_id] * pad + ids for ids, pad in zip(sequences, padding)], device=DEVICE,
    )
    mask = torch.tensor([[0] * pad + [1] * len(ids) for ids, pad in zip(sequences, padding)], device=DEVICE)
    positions = (mask.cumsum(dim=1) - 1).clamp_min(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model(
            input_ids=inputs, attention_mask=mask, position_ids=positions, use_cache=False, logits_to_keep=1,
        )
    return output.logits[:, -1].index_select(1, label_ids).float(), inputs.numel()

def step(model, encoder, label_ids, batch, microbatch, optimizer, params, pad_to=None):
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=DEVICE)
    padded = 0
    for start in range(0, len(batch), microbatch):
        examples = batch[start:start + microbatch]
        logits, positions = forward(model, encoder, label_ids, examples, pad_to=pad_to)
        gold = torch.tensor([item[2] for item in examples], device=DEVICE)
        loss = F.cross_entropy(logits, gold, reduction="sum") / len(batch)
        loss.backward()
        total_loss += loss.detach()
        padded += positions
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return total_loss, norm, padded

def train_rows(count):
    if count <= 0:
        raise ValueError("Expected a positive train size")
    with POOL.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in islice(stream, count)]
    if len(rows) != count or any(row["split"] != "train" or row["target"] not in LABELS for row in rows):
        raise ValueError("Requested more training records than the pool provides, or input records are invalid")
    return rows

def gpu_memory():
    free, total = torch.cuda.mem_get_info(DEVICE)
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated(DEVICE) / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved(DEVICE) / 2**30,
        "device_free_gib": free / 2**30,
        "device_total_gib": total / 2**30,
    }

def probe(args, model, encoder, params, label_ids, optimizer, summary):
    full = []
    for row in train_rows(1024):
        example = encode(encoder, row)
        if len(example[0]) >= 1000:
            full.append(example)
            if len(full) == args.effective_batch * 3:
                break
    if len(full) < args.effective_batch * 3:
        raise ValueError("Benchmark needs three distinct batches of long prompts")
    model.train()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    times, losses, norms = [], [], []
    for index in range(args.probe_steps + 2):
        offset = (index % 3) * args.effective_batch
        batch = full[offset:offset+args.effective_batch]
        torch.cuda.synchronize()
        started = time.perf_counter()
        loss, norm, _ = step(model, encoder, label_ids, batch, args.microbatch, optimizer, params, CONTEXT)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        print(f"probe update {index + 1}/{args.probe_steps + 2}: {elapsed:.3f}s", flush=True)
        if index >= 2:
            times.append(elapsed)
            losses.append(loss.item())
            norms.append(norm.item())
    changed = any(p.detach().abs().max().item() > 0 for name, p in model.named_parameters() if "lora_B" in name)
    if not changed or not all(math.isfinite(x) for x in losses + norms):
        raise ValueError("NF4 probe did not produce finite LoRA updates")
    report = {
        **summary, **gpu_memory(), "mode": "probe", "microbatch": args.microbatch,
        "effective_batch": args.effective_batch, "padded_tokens_per_example": CONTEXT,
        "warmup_updates": 2, "measured_updates": len(times),
        "steps_seconds": times, "seconds_per_update": sum(times) / len(times),
        "examples_per_second": len(times) * args.effective_batch / sum(times),
        "padded_tokens_per_second": len(times) * args.effective_batch * CONTEXT / sum(times),
        "losses": losses, "lora_updates_verified": changed,
    }
    suffix = "-no-recompute" if args.no_gradient_checkpointing else ""
    write_json(args.output_dir / f"probe-batch{args.microbatch}{suffix}.json", report)
    print(json.dumps(report, indent=2), flush=True)

@torch.inference_mode()
def score(model, encoder, label_ids, original, swapped, rows, batch_size):
    model.eval()
    result = []
    for start in range(0, len(rows), batch_size):
        end = start + batch_size
        left, _ = forward(model, encoder, label_ids, original[start:end])
        right, _ = forward(model, encoder, label_ids, swapped[start:end])
        left = left.softmax(dim=1).tolist()
        right = right.softmax(dim=1).tolist()
        for index, row in enumerate(rows[start:end]):
            result.append({
                "id": row["id"], "original_probabilities": left[index],
                "swapped_probabilities": right[index], "truncated": original[start + index][1],
            })
    return result

def write_predictions(path, rows):
    pending = path.with_suffix(".jsonl.tmp")
    with pending.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    pending.replace(path)

def fit(args, model, encoder, params, label_ids, optimizer, summary):
    rows = train_rows(args.train_rows)
    val = load_records(VAL)
    holdout = load_records(HOLDOUT)
    assert len(val) == 512 and len(holdout) == 2048
    for key in ("id", "group_id"):
        if {row[key] for row in rows} & {row[key] for row in val + holdout}:
            raise ValueError(f"Training split overlaps evaluation on {key}")
    out = args.output_dir / "trained"
    out.mkdir(parents=True, exist_ok=False)
    history = []
    train_start = time.perf_counter()
    train_set = [item for row in rows for item in (encode(encoder, row), encode(encoder, swap_responses(row)))]
    val_original = [encode(encoder, row) for row in val]
    val_swapped = [encode(encoder, swap_responses(row)) for row in val]
    print(f"Encoded {len(rows)} unique rows x2 in {time.perf_counter()-train_start:.1f} seconds.", flush=True)

    # Random buckets provide length-homogeneous microbatches while mixing the update order.
    rng = random.Random(SEED)
    shuffled = list(range(len(train_set)))
    rng.shuffle(shuffled)
    effective = args.effective_batch
    batches = []
    for start in range(0, len(shuffled), effective * 24):
        bucket = sorted(shuffled[start:start+effective*24], key=lambda i: len(train_set[i][0]))
        batches.extend(bucket[b:b+effective] for b in range(0, len(bucket), effective))
    rng.shuffle(batches)
    total = len(batches)
    milestones = {math.ceil(total * portion / args.checkpoints) for portion in range(1, args.checkpoints + 1)}
    best = None
    best_step = None
    best_predictions = None
    torch.cuda.reset_peak_memory_stats(DEVICE)
    padded_tokens = actual_tokens = seen = 0
    losses = []
    timing_start = time.perf_counter()
    training_seconds = 0.0
    torch.cuda.synchronize()
    model.train()
    for current, indices in enumerate(batches, 1):
        batch = [train_set[index] for index in indices]
        lr = args.lr * min(1.0, current / max(10, math.ceil(.05 * total)))
        lr *= 0.1 + 0.9 * (1 + math.cos(math.pi * (current - 1) / total)) / 2
        optimizer.param_groups[0]["lr"] = lr
        loss, norm, padded = step(model, encoder, label_ids, batch, args.microbatch, optimizer, params)
        losses.append(loss)
        seen += len(batch)
        actual_tokens += sum(len(item[0]) for item in batch)
        padded_tokens += padded
        if current % 50 == 0 or current in milestones:
            avg = torch.stack(losses).mean().item()
            losses.clear()
            elapsed = training_seconds + time.perf_counter() - timing_start
            print(f"step={current}/{total} rows={seen}/{len(train_set)} loss={avg:.5f} "
                  f"samples/s={seen/elapsed:.2f} tf={elapsed:.1f}s", flush=True)
        if current in milestones:
            torch.cuda.synchronize()
            training_seconds += time.perf_counter() - timing_start
            metrics = score(model, encoder, label_ids, val_original, val_swapped, val, args.eval_batch)
            def gold_probability(row, pred):
                idx = LABELS.index(row["target"])
                return (pred["original_probabilities"][idx] + pred["swapped_probabilities"][[1, 0, 2][idx]]) / 2
            loss_val = -math.fsum(
                math.log(max(gold_probability(row, pred), 1e-300)) for row, pred in zip(val, metrics)
            ) / len(val)
            checkpoint = out / f"checkpoint-{current}"
            model.save_pretrained(checkpoint, safe_serialization=True)
            history.append({"step": current, "examples": seen, "validation_dual_raw_log_loss": loss_val})
            write_json(out / "checkpoint_scores.json", history)
            if best is None or loss_val < best:
                best, best_predictions, best_step = loss_val, metrics, current
            print(f"checkpoint={current} val_dual_raw_log_loss={loss_val:.6f} (best at {best_step})", flush=True)
            model.train()
            torch.cuda.synchronize()
            timing_start = time.perf_counter()

    if seen != len(train_set) or best_step is None:
        raise ValueError("Incomplete augmented epoch")
    checkpoint = out / f"checkpoint-{best_step}"
    state = load_file(checkpoint / "adapter_model.safetensors")
    set_peft_model_state_dict(model, state)
    for key, value in get_peft_model_state_dict(model).items():
        if not torch.equal(value.cpu(), state[key]):
            raise ValueError("Best checkpoint reload differs")
    if not any(torch.count_nonzero(value) > 0 for key, value in state.items() if "lora_B" in key):
        raise ValueError("Checkpoint has no LoRA update")
    with POOL.open("rb") as stream:
        subset_sha256 = hashlib.sha256(b"".join(islice(stream, len(rows)))).hexdigest()
    summary.update({
        "status": "trained", "original_train_rows": len(rows), "augmented_train_examples": seen,
        "optimizer_steps": total, "best_step": best_step, "best_val_dual_raw_loss": best,
        "best_adapter_path": str(checkpoint), "best_adapter_sha256": sha256_file(checkpoint / "adapter_model.safetensors"),
        "train_truncated_examples": sum(item[1] for item in train_set),
        "training_seconds": training_seconds, "examples_per_second": seen / training_seconds,
        "nonpadding_tokens_per_second": actual_tokens / training_seconds,
        "padded_tokens_per_second": padded_tokens / training_seconds,
        "microbatch": args.microbatch, "effective_batch": args.effective_batch, "peak_learning_rate": args.lr,
        "data_sha256": {"train_pool": sha256_file(POOL), "train_subset": subset_sha256,
                        "val": sha256_file(VAL), "holdout": sha256_file(HOLDOUT)},
        **gpu_memory(),
    })
    write_json(out / "run_summary.json", summary)
    write_predictions(out / "validation_predictions.jsonl", best_predictions)
    print(f"Scoring holdout from checkpoint-{best_step}", flush=True)
    benchmark = time.perf_counter()
    held = score(model, encoder, label_ids, [encode(encoder, row) for row in holdout],
                 [encode(encoder, swap_responses(row)) for row in holdout], holdout, args.eval_batch)
    write_predictions(out / "holdout_predictions.jsonl", held)
    summary.update(status="completed", holdout_seconds=time.perf_counter() - benchmark)
    write_json(out / "run_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("probe", "train"))
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--output-dir", type=Path, default=RESULTS,
                     help="Directory for training outputs or probe reports")
    cli.add_argument("--microbatch", type=int, default=4)
    cli.add_argument("--effective-batch", type=int, default=16)
    cli.add_argument("--eval-batch", type=int, default=8)
    cli.add_argument("--probe-steps", type=int, default=6)
    cli.add_argument("--train-rows", type=int, default=10000)
    cli.add_argument("--checkpoints", type=int, default=3)
    cli.add_argument("--lr", type=float, default=1e-4)
    cli.add_argument("--no-gradient-checkpointing", action="store_true")
    args = cli.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.mode == "train" and (args.output_dir / "trained").exists():
        cli.error(f"Training output already exists under {args.output_dir}. Choose a new --output-dir.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required")
    if args.microbatch < 1 or args.effective_batch % args.microbatch:
        raise ValueError("Effective batch must be divisible by a positive microbatch")
    seed_everything(SEED)
    model, encoder, params, summary = load_policy(args.weights, not args.no_gradient_checkpointing)
    label_ids = torch.tensor(encoder.label_ids, device=DEVICE)
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=True)
    print(json.dumps(summary), flush=True)
    action = probe if args.mode == "probe" else fit
    action(args, model, encoder, params, label_ids, optimizer, summary)

if __name__ == "__main__":
    main()
