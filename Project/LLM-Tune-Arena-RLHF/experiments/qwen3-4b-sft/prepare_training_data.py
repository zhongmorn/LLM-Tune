"""Prepare nested training budgets while preserving the archived evaluation splits."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


RUN = Path(__file__).resolve().parent
ROOT = next(parent for parent in RUN.parents if (parent / "Datasets/human_preference/task.py").is_file())
sys.path.insert(0, str(ROOT))

from Datasets.human_preference.task import (
    SOURCE,
    _install_file,
    _read_csv,
    _sha256,
    _split_record,
    _write_split,
    load_records,
)


DATA = RUN.parents[1] / "data/qwen3-4b-sft"
FROZEN = DATA / "frozen"
DEFAULT_SOURCE = ROOT / "Datasets/human_preference/raw/train.csv"


def read_frozen(path: Path, expected_hash: str, expected_count: int) -> list[dict]:
    if _sha256(path) != expected_hash:
        raise ValueError(f"{path}: archived file differs from its manifest")
    rows = load_records(path)
    if len(rows) != expected_count:
        raise ValueError(f"{path}: expected {expected_count} records, found {len(rows)}")
    return rows


def file_info(path: Path, rows: list[dict]) -> dict:
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": _sha256(path),
        "count": len(rows),
        "unique_questions": len({row["group_id"] for row in rows}),
        "label_counts": dict(sorted(Counter(row["target"] for row in rows).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = args.source.resolve()
    old_manifest = json.loads((FROZEN / "split_manifest.json").read_text(encoding="utf-8"))
    holdout_manifest = json.loads((FROZEN / "holdout_manifest.json").read_text(encoding="utf-8"))
    source_hash = _sha256(source)
    if source_hash != old_manifest["inputs"]["train_sha256"] or source_hash != holdout_manifest["source"]["sha256"]:
        raise ValueError("Source CSV does not match both archived split manifests")

    prior_train_path = FROZEN / "train.jsonl"
    val_path = FROZEN / "val.jsonl"
    holdout_path = FROZEN / "holdout_labels.jsonl"
    prior_train = read_frozen(prior_train_path, old_manifest["splits"]["train"]["sha256"], 5000)
    val = read_frozen(val_path, old_manifest["splits"]["val"]["sha256"], 512)
    holdout = read_frozen(holdout_path, holdout_manifest["files"]["holdout_labels.jsonl"]["sha256"], 2048)

    reserved_ids = {row["id"] for row in val + holdout}
    reserved_groups = {row["group_id"] for row in val + holdout}
    if {row["id"] for row in val} & {row["id"] for row in holdout}:
        raise ValueError("Validation and holdout IDs overlap")
    if {row["group_id"] for row in val} & {row["group_id"] for row in holdout}:
        raise ValueError("Validation and holdout normalized question groups overlap")
    if any(row["id"] in reserved_ids or row["group_id"] in reserved_groups for row in prior_train):
        raise ValueError("The preserved training prefix overlaps an evaluation split")

    source_rows = _read_csv(source, labeled=True)
    source_by_id = {row["id"]: row for row in source_rows}
    for row in prior_train + val + holdout:
        if row != _split_record(source_by_id[row["id"]], row["split"]):
            raise ValueError(f"{row['id']}: archived record differs from the current task parser")

    eligible = [
        row for row in source_rows
        if row["id"] not in reserved_ids and row["group_id"] not in reserved_groups
    ]
    prefix_ids = {row["id"] for row in prior_train}
    new_rows = [row for row in eligible if row["id"] not in prefix_ids]
    random.Random(args.seed).shuffle(new_rows)
    training_rows = prior_train + new_rows
    if len(training_rows) != len(eligible) or len({row["id"] for row in training_rows}) != len(training_rows):
        raise RuntimeError("Training pool is not a unique, complete enumeration of eligible records")

    output = DATA
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output) as scratch:
        staging = Path(scratch)
        train_path = staging / "train_pool.jsonl"
        train_info = _write_split(train_path, training_rows, "train")
        prepared = load_records(train_path)
        if prepared[:len(prior_train)] != prior_train:
            raise RuntimeError("The archived training prefix changed during serialization")
        with train_path.open("rb") as stream:
            prefix_bytes = b"".join(next(stream) for _ in prior_train)
        if prefix_bytes != prior_train_path.read_bytes():
            raise RuntimeError("The first 5000 serialized rows differ from the archived training file")

        prepared_ids = {row["id"] for row in prepared}
        prepared_groups = {row["group_id"] for row in prepared}
        id_overlap = prepared_ids & reserved_ids
        group_overlap = prepared_groups & reserved_groups
        if id_overlap or group_overlap:
            raise RuntimeError("Serialized training pool overlaps validation or holdout")

        manifest = {
            "schema_version": 1,
            # Every accepted CSV matches the frozen source hash. Record the canonical path.
            "source": {"url": SOURCE, "path": DEFAULT_SOURCE.relative_to(ROOT).as_posix(),
                       "sha256": source_hash, "count": len(source_rows)},
            "seed": args.seed,
            "ordering": "archived 5000 training rows unchanged, followed by eligible new rows shuffled with random.Random(seed) from source CSV order",
            "nested_budgets": "take the first N rows of train_pool.jsonl for any N from 1 through train_pool.count",
            "exclusion_protocol": "exclude any validation or holdout row ID or normalized question group_id from the existing task parser",
            "preserved_train_prefix": file_info(prior_train_path, prior_train),
            "evaluation_splits": {"val": file_info(val_path, val), "holdout": file_info(holdout_path, holdout)},
            "excluded_unique_ids": len(reserved_ids),
            "excluded_unique_question_groups": len(reserved_groups),
            "excluded_source_rows": len(source_rows) - len(eligible),
            "appended_new_rows": len(new_rows),
            "train_pool": {"path": "train_pool.jsonl", **train_info},
            "verification": {
                "source_records_match_archives": True,
                "prefix_order_and_bytes_preserved": True,
                "duplicate_train_ids": len(prepared) - len(prepared_ids),
                "evaluation_id_overlap": len(id_overlap),
                "evaluation_question_group_overlap": len(group_overlap),
                "all_eligible_source_rows_included": True,
            },
        }
        manifest_path = staging / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        _install_file(train_path, output / train_path.name)
        _install_file(manifest_path, output / manifest_path.name)

    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
