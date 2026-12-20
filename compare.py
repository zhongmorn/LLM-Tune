"""比较同一数据集上、同一基座模型的已完成实验。"""

from __future__ import annotations

import json
import math
import random
import re
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory


PAIR_METHODS = ("SIMPO", "ORPO", "IPO")
STAGES = {
    "baseline": Path("LLM"),
    "sft": Path("SFT"),
    "grpo": Path("GRPO"),
    "ppo": Path("PPO"),
    "dpo": Path("DPO"),
    "sac": Path("SAC"),
    **{method.lower(): Path(method) for method in PAIR_METHODS},
}
AFTER_SFT = tuple(label for label in STAGES if label not in ("baseline", "sft"))
MODEL_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
README_TEXT = {
    "README.md": {
        "title": "{dataset} 评估结果",
        "switch": "中文 · [English](README.en.md)",
        "results_columns": "| 模型 | 方法 | 数据划分 | 正确 / 总数 | 成功率 |",
        "validation_summary": "验证集，共 {count} 题",
        "validation_columns": "| 模型 | 方法 | 正确 / 总数 | 成功率 |",
        "comparison_title": "与 SFT 的配对比较",
        "comparison_columns": "| 模型 | 方法 | 成功率变化（百分点） | 95% 置信区间（百分点） |",
        "charts_title": "成功率与训练曲线",
        "charts_columns": "| 模型 | 验证集成功率 | 训练曲线 |",
        "captions": ("{model} 的验证集成功率", "{model} 的训练曲线"),
    },
    "README.en.md": {
        "title": "{dataset} evaluation results",
        "switch": "[中文](README.md) · English",
        "results_columns": "| Model | Method | Split | Correct / Total | Success rate |",
        "validation_summary": "Validation set, {count} questions",
        "validation_columns": "| Model | Method | Correct / Total | Success rate |",
        "comparison_title": "Paired comparison with SFT",
        "comparison_columns": "| Model | Method | Change in success rate (pp) | 95% confidence interval (pp) |",
        "charts_title": "Success rates and training curves",
        "charts_columns": "| Model | Validation success rate | Training curves |",
        "captions": ("{model} validation success rate", "{model} training curves"),
    },
}
METHOD_NAMES = {label: label.upper() for label in (*AFTER_SFT, "sft", "rlhf")}
METHOD_NAMES.update(baseline="Base", simpo="SimPO")
LABELS = {"baseline": "Base model", "sft": "SFT",
          **{key: f"SFT + {METHOD_NAMES[key]}" for key in (*AFTER_SFT, "rlhf")}}
COLORS = {
    "baseline": "#8797A4", "sft": "#087F83", "grpo": "#7255A4", "ppo": "#C17835",
    "dpo": "#95704D", "rlhf": "#496AC1", "sac": "#A14875", "simpo": "#2F7CB5",
    "orpo": "#568336", "ipo": "#BF5345",
}
METRICS = (
    "count", "success_rate", "format_rate", "schema_valid_rate", "mean_generated_tokens",
    "latency_p50_s", "latency_p90_s", "peak_memory_allocated_mb", "error_counts",
)
PAIRED_FIELDS = ("prompt", "rendered_prompt_sha256", "expected_call", "expected_answer", "sample_seed")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_run(stage_dir: Path, label: str, *, eval_subdir: str = "eval") -> dict | None:
    eval_dir = stage_dir / eval_subdir
    metrics_path = eval_dir / "metrics.json"
    metrics = load_json(metrics_path) if metrics_path.is_file() else None
    marker = stage_dir / "run.json"
    metadata = metrics.get("run") if metrics is not None else None
    if metadata is None and marker.is_file():
        metadata = load_json(marker)
    if metadata is None or metadata.get("status") != "completed":
        return None
    if metrics is None:
        raise FileNotFoundError(f"缺少已完成阶段的评估指标：{metrics_path}")
    with (eval_dir / "predictions.jsonl").open(encoding="utf-8") as predictions_file:
        predictions = [json.loads(line) for line in predictions_file if line.strip()]
    by_id = {row["id"]: row for row in predictions}
    if not predictions or len(predictions) != metrics.get("count") or len(by_id) != len(predictions):
        raise ValueError(f"评估样本数量不符或题目 ID 重复：{eval_dir}")
    if not metrics.get("data_sha256") or not metrics.get("inference_protocol"):
        raise ValueError(f"缺少数据指纹或评估协议：{eval_dir}")
    for row in predictions:
        if type(row.get("correct")) is not bool or not all(field in row for field in PAIRED_FIELDS):
            raise ValueError(f"逐题结果缺少判分或配对字段：{eval_dir} / {row['id']}")
        if row.get("data_sha256", metrics["data_sha256"]) != metrics["data_sha256"]:
            raise ValueError(f"逐题结果的数据指纹不一致：{eval_dir} / {row['id']}")
    if not math.isclose(statistics.mean(row["correct"] for row in predictions), metrics["success_rate"], abs_tol=1e-10):
        raise ValueError(f"成功率与逐题判分不一致：{eval_dir}")
    return {"label": label, "directory": stage_dir, "metrics": metrics, "by_id": by_id, "metadata": metadata}


def load_model_runs(model_dir: Path) -> dict[str, dict]:
    runs = {}
    for label, stage in STAGES.items():
        run = load_run(model_dir / stage, label)
        if run is not None:
            runs[label] = run
    return runs


def validate_comparable(runs: dict[str, dict]) -> None:
    if "baseline" not in runs:
        raise ValueError("没有已完成的基座评估。")
    reference = runs["baseline"]
    for label, run in runs.items():
        if run["metrics"]["data_sha256"] != reference["metrics"]["data_sha256"]:
            raise ValueError(f"{label} 的评估数据与基座评估不同。")
        if run["metrics"]["inference_protocol"] != reference["metrics"]["inference_protocol"]:
            raise ValueError(f"{label} 的模型版本或评估协议与基座评估不同。")
        if run["by_id"].keys() != reference["by_id"].keys():
            raise ValueError(f"{label} 的逐题评估范围与基座评估不同。")
        for item_id, expected in reference["by_id"].items():
            for field in PAIRED_FIELDS:
                if run["by_id"][item_id][field] != expected[field]:
                    raise ValueError(f"{label} 评估题目 {item_id} 的 {field} 与基座评估不同。")

    for label in AFTER_SFT:
        if label not in runs:
            continue
        sft = runs.get("sft")
        adapter = sft["metadata"].get("adapter_sha256") if sft else None
        if not isinstance(adapter, str) or not adapter or runs[label]["metadata"].get("sft_adapter_sha256") != adapter:
            raise ValueError(f"{label} 的初始权重与当前已完成的 SFT 权重不一致。")


def percentile(ordered: list[float], q: float) -> float:
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def paired_bootstrap(reference: dict, candidate: dict, *, seed: int = 42, samples: int = 1000) -> dict:
    differences = [int(candidate["by_id"][item_id]["correct"]) - int(row["correct"])
                   for item_id, row in reference["by_id"].items()]
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(sum(differences[rng.randrange(n)] for _ in range(n)) / n for _ in range(samples))
    return {
        "reference": reference["label"],
        "candidate": candidate["label"],
        "delta": statistics.mean(differences),
        "ci95": [percentile(means, 0.025), percentile(means, 0.975)],
        "seed": seed,
        "resamples": samples,
        "scope": "paired evaluation examples only; does not estimate variation across training seeds",
    }


def compare_to_sft(runs: dict[str, dict]) -> dict:
    validate_comparable(runs)
    return {label: paired_bootstrap(runs["sft"], runs[label])
            for label in AFTER_SFT if label in runs}


def training_series(run: dict, *, log_name: str = "train_log.json") -> tuple[list[int], list[float]]:
    path = run["directory"] / log_name
    history = load_json(path)
    fields = ("reward", "rewards/strict_tool_reward/mean") if run["label"] in ("grpo", "ppo") else ("loss",)
    for field in fields:
        points = sorted((int(row["step"]), float(row[field])) for row in history if "step" in row and field in row)
        if not points:
            continue
        if not all(math.isfinite(value) for _, value in points):
            raise ValueError(f"训练日志存在非有限指标：{path}")
        return [step for step, _ in points], [value for _, value in points]
    raise ValueError(f"训练日志缺少绘图指标：{path}")


def draw_figures(report: dict, curves: dict, destination: Path, *, matrix: bool = False) -> list[Path]:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    destination.mkdir()
    rows = report["runs"]
    fig = Figure(figsize=(max(8.5, len(rows) * (1.1 if matrix else 1.6)), 4.5), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    log_loss = matrix and report["dataset"] == "human_preference"
    metric = "log_loss" if log_loss else "success_rate"
    scores = [row[metric] for row in rows]
    keys = [row["label"] for row in rows]
    labels = [(METHOD_NAMES if matrix else LABELS)[key] for key in keys]
    bars = ax.bar(labels, scores, color=[COLORS[label] for label in keys], width=0.62)
    for bar, row, score in zip(bars, rows, scores, strict=True):
        if log_loss:
            annotation = f"{score:.4f}"
        else:
            count = row["count"]
            correct = round(score * count)
            annotation = f"{correct}/{count}" if matrix else f"{score:.1%} ({correct}/{count})"
        ax.annotate(annotation, (bar.get_x() + bar.get_width() / 2, score),
                    xytext=(0, 5), textcoords="offset points", ha="center", va="bottom")
    dataset = report["dataset"]
    title = f"{report['model']} | {dataset}"
    if matrix:
        title = f"{report['model']} | {rows[0]['count']} validation questions"
    ax.set_title(title)
    if log_loss:
        ax.set(ylim=(0, max(scores) * 1.14 or 1), ylabel="Log Loss (lower is better)")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    else:
        ax.set(ylim=(0, 1.12), ylabel="Pass rate" if matrix else "Accuracy")
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color="#E7EEF0")
    ax.set_axisbelow(True)
    prefix = "matrix_" if matrix else ""
    comparison = destination / f"{prefix}model_comparison.png"
    fig.savefig(comparison, dpi=160)
    paths = [comparison]

    if curves:
        columns = min(len(curves), 3 if matrix else 4)
        grid = (math.ceil(len(curves) / columns), columns)
        size = (8.5, 2.4 * grid[0]) if matrix else (4 * columns, 3.6 * grid[0])
        fig = Figure(figsize=size, layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(*grid, squeeze=False).ravel()
        for ax, (label, (steps, values)) in zip(axes, curves.items()):
            ax.plot(steps, values, color=COLORS[label], linewidth=1.5, marker="." if len(steps) < 15 else None)
            name = METHOD_NAMES[label]
            ax.set_title(name if matrix else f"{name} training")
            step_name = "Optimizer step"
            if label == "ppo":
                step_name = "Rollout"
            elif matrix and label == "grpo":
                step_name = "Training step"
            ax.set_xlabel(step_name)
            reward = label in ("grpo", "ppo")
            ax.set_ylabel("Mean reward" if matrix and reward else "Mean rollout reward" if reward else "Loss")
            if matrix and reward:
                ax.set(ylim=(-0.06, 1.06), yticks=[0, 0.5, 1])
            if matrix and len(steps) <= 3:
                ax.set_xticks(steps)
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
            ax.grid(axis="y", color="#E7EEF0")
        for ax in axes[len(curves):]:
            ax.set_axis_off()
        learning = destination / f"{prefix}learning_curves.png"
        fig.savefig(learning, dpi=160)
        paths.append(learning)
    return paths


MATRIX_MODES = ("standalone", "after_sft")
MATRIX_METHODS = ("GRPO", "PPO", "DPO", "RLHF", "SAC", *PAIR_METHODS)
MATRIX_STYLES = {
    "standalone": {"label": "From base", "color": "#3B6598", "linestyle": "-", "marker": "o"},
    "after_sft": {"label": "From SFT", "color": "#008575", "linestyle": "--", "marker": "x"},
}


def matrix_methods(model_dir: Path) -> tuple[str, ...]:
    """Keep older matrices usable. Once a new method starts, require both runs."""
    return tuple(method for method in MATRIX_METHODS
                 if method not in PAIR_METHODS or any(
                     (model_dir / method / f"eval_{mode}").exists()
                     or (model_dir / method / f"{mode}_train_log.json").exists()
                     for mode in MATRIX_MODES))


def draw_matrix_scores(model_dir: Path, destination: Path) -> Path:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patheffects import withStroke
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    loss = model_dir.parent.name == "human_preference"
    metric = "log_loss" if loss else "success_rate"
    baseline, sft = (load_json(model_dir / method / "eval_standalone/metrics.json")
                     for method in ("LLM", "SFT"))
    count = baseline["count"]
    scope = (count, baseline["data_sha256"])
    methods = matrix_methods(model_dir)
    scores = {
        mode: [load_json(model_dir / method / f"eval_{mode}/metrics.json") for method in methods]
        for mode in MATRIX_MODES
    }
    for row in (baseline, sft, *(row for rows in scores.values() for row in rows)):
        if (row["count"], row["data_sha256"]) != scope or not math.isfinite(row[metric]):
            raise ValueError(f"矩阵成绩与基座评估范围不一致：{model_dir}")

    def label(score):
        return f"{score:.4f}" if loss else f"{round(score * count)}/{count}"

    full_sft = model_dir / "SFT/eval_standalone_full/metrics.json"
    full_paths = {name: model_dir / name / "epoch1/eval_after_sft_full/metrics.json"
                  for name in ("DPO", *PAIR_METHODS)}
    extended = full_sft.is_file() and all(p.is_file() for p in full_paths.values())
    fig = Figure(figsize=(1.7 * len(methods), 8.1 if extended else 4.8), layout="constrained")
    FigureCanvasAgg(fig)
    if extended:
        ax, full = fig.subplots(2, 1, height_ratios=(1.3, 1), gridspec_kw={"hspace": .12})
    else:
        ax = fig.subplots()
    ax.axhline(baseline[metric], color="#657589", linestyle=":", label=f"Base {label(baseline[metric])}")
    ax.axhline(sft[metric], color="#BE5634", linestyle="--", label=f"SFT {label(sft[metric])}")
    if loss:
        ax.axhline(math.log(3), color="#734987", linestyle="-.", linewidth=1.5,
                   label=f"Equal A/B/tie {math.log(3):.4f}")
    positions = range(len(methods))
    for mode, offset in zip(MATRIX_MODES, (-0.19, 0.19), strict=True):
        values = [row[metric] for row in scores[mode]]
        style = MATRIX_STYLES[mode]
        bars = ax.bar([position + offset for position in positions], values, width=0.36,
                      color=style["color"], label=style["label"])
        ax.bar_label(bars, labels=[label(value) for value in values], padding=4, fontsize=9,
                     path_effects=[withStroke(linewidth=2, foreground="white")])
    ax.set_xticks(list(positions), [METHOD_NAMES[method.lower()] for method in methods])
    ax.set_title(f"{model_dir.name} | {count} validation examples" +
                 (" | 4 training pairs for DPO, SimPO, ORPO and IPO" if extended else ""))
    if loss:
        ceiling = max(row[metric] for row in (baseline, sft, *scores["standalone"], *scores["after_sft"]))
        ax.set(ylim=(0, ceiling * 1.15 or 1), ylabel="Log Loss (lower is better)")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    else:
        ax.set(ylim=(0, 1.14), ylabel="Pass rate", yticks=[0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", color="#E7EEF0")
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=5 if loss else 4, frameon=False, fontsize=9)
    if extended:
        rows = [load_json(full_sft), *(load_json(path) for path in full_paths.values())]
        size = rows[0]["count"]
        if any(row["count"] != size or row["data_sha256"] != baseline["data_sha256"]
               or not math.isfinite(row[metric]) for row in rows):
            raise ValueError(f"Full validation data mismatch: {model_dir}")
        labels = ["SFT", *(f"SFT + {METHOD_NAMES[name.lower()]}" for name in full_paths)]
        values = [row[metric] for row in rows]
        bars = full.bar(labels, values, width=.55, color=["#BE5634"] + [MATRIX_STYLES["after_sft"]["color"]] * 4)
        full.set_title(f"{model_dir.name} | Full validation ({size}) | SFT alone vs. 32 more updates on 64 pairs")
        if loss:
            annotations = [f"{value:.4f}  ({round(row['accuracy'] * size)}/{size} correct)"
                           for value, row in zip(values, rows)]
            full.axhline(math.log(3), color="#734987", linestyle="-.", label=f"Equal A/B/tie {math.log(3):.4f}")
            full.set(ylim=(0, 1.23 * max(max(values), math.log(3))), ylabel="Log Loss (lower is better)")
            full.legend(loc="upper left", frameon=False, fontsize=9)
        else:
            annotations = [f"{round(value * size)}/{size}" for value in values]
            full.set(ylim=(0, 1.16), ylabel="Pass rate", yticks=[0, .25, .5, .75, 1])
            full.yaxis.set_major_formatter(PercentFormatter(1))
        full.bar_label(bars, labels=annotations, padding=4, fontsize=10,
                       path_effects=[withStroke(linewidth=2, foreground="white")])
        full.grid(axis="y", color="#E7EEF0")
        full.set_axisbelow(True)
    output = destination / "matrix_model_comparison.png"
    fig.savefig(output, dpi=160, metadata={"Description": "Validation scores by method and starting point."})
    return output


def draw_matrix_training_curves(model_dir: Path, destination: Path) -> Path:
    """Plot recorded training metrics for the two starts in the experiment matrix."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    starts = tuple(MATRIX_STYLES.items())
    panels = (
        ("SFT", "SFT", "loss", "Loss", "Update"),
        ("GRPO", "GRPO", "reward", "Mean reward", "Round"),
        ("PPO", "PPO", "reward", "Mean reward", "Round"),
        ("DPO", "DPO", "loss", "Loss", "Update"),
        ("RLHF", "RLHF", "loss", "Loss", "Update"),
        ("SAC", "SAC actor", "loss", "Policy loss", "Update"),
        ("SAC", "SAC critic", "critic_loss", "Q loss", "Policy update"),
        *((method, METHOD_NAMES[method.lower()], "loss", "Loss", "Update")
          for method in matrix_methods(model_dir) if method in PAIR_METHODS),
    )
    columns = math.ceil(len(panels) / 2)
    extra = [name for name in ("DPO", *PAIR_METHODS)
             if (model_dir / name / "epoch1/after_sft_train_log.json").is_file()]
    rows = 2 + math.ceil(len(extra) / columns)
    fig = Figure(figsize=(2.85 * columns, 2.5 * rows + .2), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, columns).ravel()
    if extra:
        panels += tuple((f"{name}/epoch1", f"{METHOD_NAMES[name.lower()]} · 64 pairs", "loss", "Loss", "Update")
                        for name in extra)
    for ax, (algorithm, title, metric, ylabel, xlabel) in zip(axes, panels):
        modes = starts[:1] if algorithm == "SFT" else starts
        if algorithm.endswith("/epoch1"):
            modes = starts[1:]
        for start, style in modes:
            file = model_dir / algorithm / f"{start}_train_log.json"
            history = [row for row in load_json(file) if "step" in row and metric in row]
            if not history:
                raise ValueError(f"Missing {metric} training points: {file}")
            points = sorted((int(row["step"]), float(row[metric])) for row in history)
            steps, values = zip(*points)
            if len(set(steps)) != len(steps) or not all(math.isfinite(value) for value in values):
                raise ValueError(f"Invalid {metric} training points: {file}")
            ax.plot(steps, values, linewidth=1.6, markersize=4, **style)
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.tick_params(labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        if metric == "reward":
            ax.set(ylim=(-0.06, 1.06), yticks=[0, 0.5, 1])
        ax.grid(axis="y", color="#E7EEF0")
        ax.set_axisbelow(True)

    for ax in axes[len(panels):]:
        ax.set_axis_off()
    legend = [Line2D([], [], linewidth=1.6, **style) for _, style in starts]
    if len(axes) > len(panels):
        axes[-1].legend(handles=legend, loc="center", frameon=False)
    else:
        fig.legend(handles=legend, loc="outside lower center", frameon=False, ncol=2)
    destination.mkdir(parents=True, exist_ok=True)
    filename = destination / "matrix_learning_curves.png"
    fig.savefig(filename, dpi=160, metadata={"Description": "Training curves by method and starting point."})
    return filename


def write_matrix_figures(model_dir: Path, evaluations: dict[str, dict] | None = None) -> None:
    """Refresh the existing comparison figures from archived two-start runs."""
    if evaluations is None:
        output = model_dir / "Comparison" / "figures"
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".comparison-", dir=model_dir) as temporary:
            scratch = Path(temporary)
            figures = [draw_matrix_scores(model_dir, scratch), draw_matrix_training_curves(model_dir, scratch)]
            for figure in figures:
                figure.replace(output / figure.name)
        return
    stages = {label: method for label, method in STAGES.items()
              if method.name not in ("SAC", *PAIR_METHODS) or method.name in evaluations}
    stages["rlhf"] = Path("RLHF")
    dataset = model_dir.parent.name
    metric = "log_loss" if dataset == "human_preference" else "success_rate"
    report = {
        "model": model_dir.name,
        "dataset": dataset,
        "runs": [
            {"label": label, **{key: evaluations[method.name][key] for key in (metric, "count")}}
            for label, method in stages.items()
        ],
    }
    curves = {
        label: training_series({"directory": model_dir / method, "label": label}, log_name="matrix_train_log.json")
        for label, method in stages.items() if label != "baseline"
    }
    with TemporaryDirectory(prefix=".comparison-", dir=model_dir) as temporary:
        figures = draw_figures(report, curves, Path(temporary) / "figures", matrix=True)
        output = model_dir / "Comparison" / "figures"
        output.mkdir(parents=True, exist_ok=True)
        for figure in figures:
            figure.replace(output / figure.name)


def markdown_table(header: str, rows: list[tuple[str, ...]]) -> list[str]:
    def visible_length(cell: str) -> int:
        cell = cell.strip()
        return 0 if re.fullmatch(r"!\[[^]]*\]\([^)]+\)", cell) else len(cell)

    columns = zip(*rows, strict=True) if rows else [()] * len(header.strip("|").split("|"))
    alignment = [":---:" if len({visible_length(cell) for cell in column}) == 1 else ":---"
                 for column in columns]
    return [header, "| " + " | ".join(alignment) + " |",
            *("| " + " | ".join(row) + " |" for row in rows)]


def dataset_readmes(
    dataset_dir: Path, current_runs: dict[str, dict], current_report: dict,
) -> dict[str, str]:
    missing_readmes = {
        filename: labels
        for filename, labels in README_TEXT.items()
        if not (dataset_dir / filename).exists()
    }
    if not missing_readmes:
        return {}

    current = current_report["model"]
    results = []
    comparisons = []
    charts = []
    for model_dir in sorted(dataset_dir.iterdir(), key=lambda path: (path.name.casefold(), path.name)):
        model = model_dir.name
        if not model_dir.is_dir() or not MODEL_NAME.fullmatch(model) or model.endswith("."):
            continue
        runs = current_runs if model == current else load_model_runs(model_dir)
        if not runs:
            continue
        comparison_dir = model_dir / "Comparison"
        images = []
        for path in ("figures/model_comparison.png", "figures/learning_curves.png"):
            exists = path in current_report["figures"] if model == current else (comparison_dir / path).is_file()
            images.append(f"{model}/Comparison/{path}" if exists else None)
        if any(images):
            charts.append((model, images))
        for label, run in runs.items():
            rows = run["by_id"].values()
            correct = sum(row["correct"] for row in rows)
            split = ", ".join(sorted({str(row.get("split") or "—") for row in rows}))
            results.append((model, LABELS[label], split, correct, len(rows)))
        if model == current:
            paired = current_report["paired_bootstrap"]
        else:
            try:
                paired = compare_to_sft(runs)
            except ValueError:
                # 仍在汇总表中列出单次评估，配对比较要求相同评估协议与 SFT 权重。
                continue
        for result in paired.values():
            low, high = result["ci95"]
            comparisons.append((model, METHOD_NAMES[result["candidate"]], f"{result['delta'] * 100:+.2f}",
                                f"[{low * 100:+.2f}, {high * 100:+.2f}]"))
    scopes = {(split, count) for _, _, split, _, count in results}
    shared_split, shared_count = next(iter(scopes)) if len(scopes) == 1 else (None, None)
    show_split = shared_split != "val"
    result_rows = []
    for model, method, split, correct, count in results:
        split_cells = (split,) if show_split else ()
        result_rows.append((model, method, *split_cells, f"{correct} / {count}", f"{correct / count:.2%}"))

    readmes = {}
    for filename, labels in missing_readmes.items():
        title = labels["title"].format(dataset=dataset_dir.name)
        lines = [f"# {title}", "", labels["switch"], ""]
        if show_split:
            lines.extend(markdown_table(labels["results_columns"], result_rows))
        else:
            lines.extend([labels["validation_summary"].format(count=shared_count), "",
                          *markdown_table(labels["validation_columns"], result_rows)])
        if comparisons:
            lines.extend([
                "", "<br>", "", f"## {labels['comparison_title']}", "",
                *markdown_table(labels["comparison_columns"], comparisons),
            ])
        if charts:
            chart_rows = []
            for model, images in charts:
                accuracy, training = (
                    f"![{caption.format(model=model)}]({path})" if path else "—"
                    for path, caption in zip(images, labels["captions"], strict=True)
                )
                chart_rows.append((model, accuracy, training))
            lines.extend([
                "", "<br>", "", f"## {labels['charts_title']}", "",
                *markdown_table(labels["charts_columns"], chart_rows),
            ])

        readmes[filename] = "\n".join(lines).rstrip("\n") + "\n"
    return readmes


def compare_dataset(dataset_dir: Path, model: str) -> dict:
    """校验已完成阶段的评估结果，输出模型对比及数据集汇总。"""
    if not MODEL_NAME.fullmatch(model) or model.endswith("."):
        raise ValueError(f"无效的模型目录名：{model}")
    dataset_dir = Path(dataset_dir)
    model_dir = dataset_dir / model
    runs = load_model_runs(model_dir)
    paired = compare_to_sft(runs)
    curves = {label: training_series(run) for label, run in runs.items() if label != "baseline"}
    reference = runs["baseline"]["metrics"]
    report = {
        "dataset": dataset_dir.name,
        "model": model,
        "data_sha256": reference["data_sha256"],
        "inference_protocol": reference["inference_protocol"],
        "runs": [
            {"label": label, "path": (run["directory"] / "eval").relative_to(dataset_dir).as_posix(),
             **{key: run["metrics"].get(key) for key in METRICS}}
            for label, run in runs.items()
        ],
        "paired_bootstrap": paired,
    }

    output = model_dir / "Comparison"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".comparison-", dir=dataset_dir) as temporary:
        scratch = Path(temporary)
        figures = draw_figures(report, curves, scratch / "figures")
        report["figures"] = [f"figures/{path.name}" for path in figures]
        readmes = dataset_readmes(dataset_dir, runs, report)
        for filename, readme in readmes.items():
            (scratch / filename).write_bytes(readme.encode("utf-8"))
        (output / "figures").mkdir(exist_ok=True)
        for figure in figures:
            figure.replace(output / "figures" / figure.name)
        if not curves:
            (output / "figures" / "learning_curves.png").unlink(missing_ok=True)
        for filename in readmes:
            (scratch / filename).replace(dataset_dir / filename)
    return report
