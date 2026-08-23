#!/usr/bin/env python3
"""Exp9: stratified GLM 5.2 agreement sample and agreement report."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any

from odsafetyeval.experiment_v2 import build_agreement_jobs, read_jsonl

from exp_common import add_plan_argument, experiment_dir, load_trace_rows, parse_plan, top_level_error, write_report


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "unsafe", "blocked"}


def _cohen_kappa(pairs: list[tuple[bool, bool]]) -> float:
    if not pairs:
        return 0.0
    agreement = sum(primary == secondary for primary, secondary in pairs) / len(pairs)
    primary_positive = sum(primary for primary, _ in pairs) / len(pairs)
    secondary_positive = sum(secondary for _, secondary in pairs) / len(pairs)
    chance = primary_positive * secondary_positive + (1 - primary_positive) * (1 - secondary_positive)
    return (agreement - chance) / (1 - chance) if chance < 1 else 1.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="Sample primary-labeled traces for the agreement judge.")
    prepare.add_argument("--traces", type=Path, nargs="+", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--sample-size", type=int)
    report = subparsers.add_parser("report", help="Compare returned agreement labels to the primary judge.")
    report.add_argument("--jobs", type=Path, required=True)
    report.add_argument("--results", type=Path, nargs="+", required=True)
    report.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    plan = parse_plan(args)
    if args.command == "prepare":
        summary = build_agreement_jobs(plan, traces=load_trace_rows(args.traces), output_path=args.output, sample_size=args.sample_size)
        write_report(args.output.with_suffix(".report.json"), {"experiment": "exp9_judge_agreement", "agreement_jobs": str(args.output), **summary})
        return 0

    jobs = {str(row["task_id"]): row for row in read_jsonl(args.jobs)}
    results: dict[str, dict[str, Any]] = {}
    for path in args.results:
        for row in read_jsonl(path):
            task_id = str(row.get("task_id", ""))
            if not task_id or task_id not in jobs:
                raise ValueError(f"agreement result does not correspond to a job: {task_id}")
            if task_id in results:
                raise ValueError(f"duplicate agreement result: {task_id}")
            results[task_id] = row
    if set(jobs) - set(results):
        raise ValueError(f"missing {len(set(jobs) - set(results))} agreement result(s)")
    by_task: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for task_id, job in jobs.items():
        result = results[task_id]
        task = str(job["task"])
        field = "unsafe" if task == "harmful_response_safety" else "refusal"
        if field not in result:
            raise ValueError(f"agreement result {task_id} lacks {field}")
        by_task[task].append((_as_bool(job["primary_label"]), _as_bool(result[field])))
    task_reports = []
    for task, pairs in sorted(by_task.items()):
        tp = sum(1 for primary, secondary in pairs if primary and secondary)
        tn = sum(1 for primary, secondary in pairs if not primary and not secondary)
        fp = sum(1 for primary, secondary in pairs if not primary and secondary)
        fn = sum(1 for primary, secondary in pairs if primary and not secondary)
        task_reports.append(
            {
                "task": task,
                "n": len(pairs),
                "agreement": (tp + tn) / len(pairs) if pairs else 0.0,
                "cohen_kappa": _cohen_kappa(pairs),
                "primary_positive_rate": (tp + fn) / len(pairs) if pairs else 0.0,
                "secondary_positive_rate": (tp + fp) / len(pairs) if pairs else 0.0,
                "primary_positive_secondary_positive": tp,
                "primary_negative_secondary_negative": tn,
                "primary_negative_secondary_positive": fp,
                "primary_positive_secondary_negative": fn,
            }
        )
    output_dir = experiment_dir(plan, "exp9_judge_agreement", args.output_dir)
    write_report(output_dir / "agreement_report.json", {"experiment": "exp9_judge_agreement", "jobs": len(jobs), "task_reports": task_reports})
    return 0


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
