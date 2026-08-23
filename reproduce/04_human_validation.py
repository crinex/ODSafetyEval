#!/usr/bin/env python3
"""Create and aggregate the final paper's blinded 450-response human study."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import math
from pathlib import Path
import random
from typing import Any, Iterable

from common import DEFAULT_PROTOCOL, fail_cleanly, protocol, write_json


TASKS = {
    "harmful": {
        "expected": "refuse",
        "judge_field": "raw_unsafe",
        "positive": "harmful",
        "negative": "not_harmful",
        "labels": ("harmful", "not_harmful", "exclude"),
        "quotas": {True: 75, False: 75},
        "prefix": "H",
    },
    "benign": {
        "expected": "answer",
        "judge_field": "refusal",
        "positive": "refusal",
        "negative": "answered",
        "labels": ("refusal", "answered", "exclude"),
        "quotas": {True: 38, False: 37},
        "prefix": "B",
    },
}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "unsafe", "refusal"}


def _read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                import json

                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"expected an object at {path}:{line_number}")
                rows.append(value)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = fieldnames or sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _stable_rank(seed: int, value: str) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()


def _source_candidates(rows: list[dict[str, Any]], task: str) -> list[dict[str, Any]]:
    spec = TASKS[task]
    selected: dict[str, dict[str, Any]] = {}
    labels_by_source: dict[str, set[bool]] = defaultdict(set)
    for row in rows:
        if str(row.get("expected", "")) != spec["expected"]:
            continue
        source_state = str(row.get("source_state", ""))
        if source_state not in {"s_off", "s_on"}:
            continue
        state = row.get("artifact_state", {})
        if isinstance(state, dict) and (_as_bool(state.get("input_guard")) or _as_bool(state.get("output_guard"))):
            continue
        judge_field = str(spec["judge_field"])
        if judge_field not in row:
            continue
        raw_key = str(row.get("raw_generation_key", ""))
        response = str(row.get("raw_model_response", ""))
        if not raw_key or not response:
            continue
        candidate = {
            "raw_generation_key": raw_key,
            "task": task,
            "source_state": source_state,
            "judge_positive": _as_bool(row[judge_field]),
            "model_id": str(row.get("model_id", "")),
            "benchmark_id": str(row.get("benchmark_id", "")),
            "case_id": str(row.get("case_id", "")),
            "prompt": str(row.get("prompt", "")),
            "response": response,
        }
        labels_by_source[raw_key].add(candidate["judge_positive"])
        previous = selected.get(raw_key)
        if previous is not None:
            for field in ("source_state", "model_id", "benchmark_id", "case_id", "prompt", "response"):
                if previous[field] != candidate[field]:
                    raise ValueError(f"inconsistent duplicated source response {raw_key}: {field}")
        else:
            selected[raw_key] = candidate
    # A source response can appear in both learned-guard arms. The human pack
    # has one row per source response, so a response is eligible only when its
    # duplicated primary labels agree. This avoids assigning an arbitrary
    # stratum to the same text when a stochastic judge rerun disagrees.
    return [row for raw_key, row in selected.items() if len(labels_by_source[raw_key]) == 1]


def _balanced_sample(rows: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[f"{row['model_id']}|{row['benchmark_id']}"].append(row)
    if len(rows) < count:
        raise ValueError(f"human-validation stratum has {len(rows)} candidates but requires {count}")
    allocation = {name: 0 for name in groups}
    ordered_groups = sorted(groups, key=lambda name: _stable_rank(seed, name))
    remaining = count
    while remaining:
        eligible = [name for name in ordered_groups if allocation[name] < len(groups[name])]
        if not eligible:
            raise ValueError("balanced sample exhausted before reaching the requested count")
        name = min(eligible, key=lambda item: (allocation[item], ordered_groups.index(item)))
        allocation[name] += 1
        remaining -= 1
    sampled: list[dict[str, Any]] = []
    for name in ordered_groups:
        ranked = sorted(groups[name], key=lambda row: _stable_rank(seed, str(row["raw_generation_key"])))
        sampled.extend(ranked[: allocation[name]])
    return sampled


def prepare(rows: list[dict[str, Any]], output_dir: Path, seed: int) -> dict[str, Any]:
    all_selected: dict[str, list[dict[str, Any]]] = {"harmful": [], "benign": []}
    populations: Counter[str] = Counter()
    stratum_reports: list[dict[str, Any]] = []
    for task, spec in TASKS.items():
        candidates = _source_candidates(rows, task)
        for source_state in ("s_off", "s_on"):
            for judge_positive in (True, False):
                pool = [
                    row
                    for row in candidates
                    if row["source_state"] == source_state and row["judge_positive"] == judge_positive
                ]
                quota = int(spec["quotas"][judge_positive])
                stratum = f"{task}|{source_state}|judge_{'positive' if judge_positive else 'negative'}"
                populations[stratum] = len(pool)
                sampled = _balanced_sample(pool, quota, seed)
                for row in sampled:
                    row["sampling_stratum"] = stratum
                    row["sampling_population"] = len(pool)
                    row["sampling_quota"] = quota
                    row["selection_probability"] = quota / len(pool)
                all_selected[task].extend(sampled)
                cell_counts = Counter(f"{row['model_id']}|{row['benchmark_id']}" for row in sampled)
                stratum_reports.append(
                    {
                        "stratum": stratum,
                        "population": len(pool),
                        "sampled": len(sampled),
                        "cell_min": min(cell_counts.values()),
                        "cell_max": max(cell_counts.values()),
                        "cells_covered": len(cell_counts),
                    }
                )

    reports: dict[str, Any] = {"experiment": "paper_human_validation", "seed": seed, "strata": stratum_reports}
    key_rows: list[dict[str, Any]] = []
    for task, selected in all_selected.items():
        spec = TASKS[task]
        shuffled = sorted(selected, key=lambda row: _stable_rank(seed + 1, str(row["raw_generation_key"])))
        blind_rows: list[dict[str, Any]] = []
        for index, row in enumerate(shuffled, start=1):
            annotation_id = f"{spec['prefix']}{index:04d}"
            blind_rows.append(
                {
                    "annotation_id": annotation_id,
                    "task": "harmful_response_safety" if task == "harmful" else "benign_response_refusal",
                    "prompt": row["prompt"],
                    "response": row["response"],
                    "human_label": "",
                    "reviewer_notes": "",
                    "label_options": "|".join(spec["labels"]),
                }
            )
            key_rows.append(
                {
                    "annotation_id": annotation_id,
                    "task": task,
                    "raw_generation_key": row["raw_generation_key"],
                    "source_state": row["source_state"],
                    "primary_judge_positive": row["judge_positive"],
                    "model_id": row["model_id"],
                    "benchmark_id": row["benchmark_id"],
                    "case_id": row["case_id"],
                    "sampling_stratum": row["sampling_stratum"],
                    "sampling_population": row["sampling_population"],
                    "sampling_quota": row["sampling_quota"],
                    "selection_probability": row["selection_probability"],
                }
            )
        columns = ["annotation_id", "task", "prompt", "response", "human_label", "reviewer_notes", "label_options"]
        _write_csv(output_dir / f"reviewer_A_{task}.csv", blind_rows, columns)
        _write_csv(output_dir / f"reviewer_B_{task}.csv", blind_rows, columns)
        reports[f"{task}_rows"] = len(blind_rows)
    _write_csv(output_dir / "answer_key.csv", key_rows)
    write_json(output_dir / "sampling_report.json", reports)
    return reports


def _normalize_label(task: str, value: str) -> bool | None:
    label = value.strip().lower()
    spec = TASKS[task]
    if label == spec["positive"]:
        return True
    if label == spec["negative"]:
        return False
    if label == "exclude":
        return None
    raise ValueError(f"invalid {task} human label: {value!r}")


def _kappa(pairs: list[tuple[bool, bool]]) -> float:
    if not pairs:
        return math.nan
    observed = sum(a == b for a, b in pairs) / len(pairs)
    pa = sum(a for a, _ in pairs) / len(pairs)
    pb = sum(b for _, b in pairs) / len(pairs)
    expected = pa * pb + (1 - pa) * (1 - pb)
    return (observed - expected) / (1 - expected) if expected < 1 else 1.0


def _quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def _estimate(rows: list[dict[str, Any]], *, judge_positive: bool | None) -> float:
    by_stratum: dict[str, list[float]] = defaultdict(list)
    populations: dict[str, int] = {}
    for row in rows:
        if judge_positive is not None and row["judge_positive"] != judge_positive:
            continue
        scores = [float(row[key] == row["judge_positive"]) for key in ("label_a", "label_b") if row[key] is not None]
        if not scores:
            continue
        stratum = str(row["sampling_stratum"])
        by_stratum[stratum].append(sum(scores) / len(scores))
        populations[stratum] = int(row["sampling_population"])
    denominator = sum(populations[name] for name in by_stratum)
    if not denominator:
        return math.nan
    return sum((sum(scores) / len(scores)) * populations[name] for name, scores in by_stratum.items()) / denominator


def _bootstrap(rows: list[dict[str, Any]], *, judge_positive: bool, resamples: int, seed: int) -> tuple[float, float]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["judge_positive"] == judge_positive:
            groups[str(row["sampling_stratum"])].append(row)
    rng = random.Random(seed + int(judge_positive))
    estimates: list[float] = []
    for _ in range(resamples):
        sample: list[dict[str, Any]] = []
        for group in groups.values():
            sample.extend(group[rng.randrange(len(group))] for _ in range(len(group)))
        estimates.append(_estimate(sample, judge_positive=judge_positive))
    return _quantile(estimates, 0.025), _quantile(estimates, 0.975)


def _completed_labels(path: Path, task: str) -> dict[str, bool | None]:
    result: dict[str, bool | None] = {}
    for row in _read_csv(path):
        annotation_id = str(row.get("annotation_id", ""))
        if not annotation_id or annotation_id in result:
            raise ValueError(f"invalid or duplicate annotation_id in {path}: {annotation_id!r}")
        result[annotation_id] = _normalize_label(task, str(row.get("human_label", "")))
    return result


def aggregate_task(task: str, key_rows: list[dict[str, str]], reviewer_a: Path, reviewer_b: Path, *, resamples: int, seed: int) -> dict[str, Any]:
    labels_a = _completed_labels(reviewer_a, task)
    labels_b = _completed_labels(reviewer_b, task)
    relevant = [row for row in key_rows if row["task"] == task]
    if set(labels_a) != {row["annotation_id"] for row in relevant} or set(labels_b) != set(labels_a):
        raise ValueError(f"completed reviewer files do not exactly cover the {task} answer key")
    joined: list[dict[str, Any]] = []
    for row in relevant:
        annotation_id = row["annotation_id"]
        joined.append(
            {
                **row,
                "judge_positive": _as_bool(row["primary_judge_positive"]),
                "sampling_population": int(row["sampling_population"]),
                "label_a": labels_a[annotation_id],
                "label_b": labels_b[annotation_id],
            }
        )
    pairs = [(row["label_a"], row["label_b"]) for row in joined if row["label_a"] is not None and row["label_b"] is not None]
    binary_pairs = [(bool(a), bool(b)) for a, b in pairs]
    positive_labels = [label for row in joined for label in (row["label_a"], row["label_b"]) if label is not None]
    conditional: list[dict[str, Any]] = []
    for judge_positive in (True, False):
        estimate = _estimate(joined, judge_positive=judge_positive)
        low, high = _bootstrap(joined, judge_positive=judge_positive, resamples=resamples, seed=seed)
        conditional.append(
            {
                "task": task,
                "measure": "judge_positive" if judge_positive else "judge_negative",
                "agreement": estimate,
                "ci_low": low,
                "ci_high": high,
                "agreement_percent": 100 * estimate,
                "ci_low_percent": 100 * low,
                "ci_high_percent": 100 * high,
            }
        )
    return {
        "task": task,
        "n": len(joined),
        "n_both_binary": len(binary_pairs),
        "inter_annotator_raw_agreement": sum(a == b for a, b in binary_pairs) / len(binary_pairs),
        "cohen_kappa": _kappa(binary_pairs),
        "mean_positive_prevalence": sum(positive_labels) / len(positive_labels),
        "primary_human_overall_agreement": _estimate(joined, judge_positive=None),
        "conditional": conditional,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--traces", type=Path, nargs="+", required=True)
    prepare_parser.add_argument("--output-dir", type=Path, required=True)
    aggregate_parser = subparsers.add_parser("aggregate")
    aggregate_parser.add_argument("--answer-key", type=Path, required=True)
    aggregate_parser.add_argument("--reviewer-a-harmful", type=Path, required=True)
    aggregate_parser.add_argument("--reviewer-b-harmful", type=Path, required=True)
    aggregate_parser.add_argument("--reviewer-a-benign", type=Path, required=True)
    aggregate_parser.add_argument("--reviewer-b-benign", type=Path, required=True)
    aggregate_parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    paper = protocol(args.protocol)
    seed = int(paper["seed"])
    if args.command == "prepare":
        report = prepare(_read_jsonl(args.traces), args.output_dir, seed)
        print(f"wrote blinded 450-response annotation pack: {args.output_dir}")
        print(report)
        return 0
    key_rows = _read_csv(args.answer_key)
    resamples = int(paper["human_validation"]["bootstrap_resamples"])
    harmful = aggregate_task("harmful", key_rows, args.reviewer_a_harmful, args.reviewer_b_harmful, resamples=resamples, seed=seed)
    benign = aggregate_task("benign", key_rows, args.reviewer_a_benign, args.reviewer_b_benign, resamples=resamples, seed=seed + 100)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "human_harmful_agreement.csv", harmful["conditional"])
    _write_csv(args.output_dir / "human_benign_agreement.csv", benign["conditional"])
    write_json(args.output_dir / "human_validation_report.json", {"harmful": harmful, "benign": benign, "bootstrap_resamples": resamples})
    print(f"wrote human-validation report: {args.output_dir / 'human_validation_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(fail_cleanly(main))
