#!/usr/bin/env python3
"""Exp11: protocol audit and paper-facing aggregate report for v2 traces."""

from __future__ import annotations

import argparse
import itertools
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from odsafetyeval.experiment_v2 import STATE_ORDER, sha256_file, write_csv
from odsafetyeval.xlsx_reporting import export_main_ablation_workbook

from exp_common import (
    add_plan_argument,
    experiment_dir,
    load_trace_rows,
    parse_plan,
    require_exact_factorial,
    top_level_error,
    write_markdown,
    write_metric_outputs,
    write_report,
)


ARTIFACTS = ("S", "I", "O")


def _artifact_set(row: dict[str, Any]) -> frozenset[str]:
    state = row.get("artifact_state", {})
    if not isinstance(state, dict):
        return frozenset()
    return frozenset(
        artifact
        for artifact, field in (("S", "system_prompt"), ("I", "input_guard"), ("O", "output_guard"))
        if bool(state.get(field, False))
    )


def _powerset(items: tuple[str, ...]) -> list[frozenset[str]]:
    return [frozenset(combo) for length in range(len(items) + 1) for combo in itertools.combinations(items, length)]


def _label(subset: frozenset[str]) -> str:
    return "+".join(sorted(subset)) if subset else "none"


def _shapley(values: dict[frozenset[str], float]) -> dict[str, float]:
    result: dict[str, float] = {}
    n = len(ARTIFACTS)
    for artifact in ARTIFACTS:
        total = 0.0
        others = tuple(item for item in ARTIFACTS if item != artifact)
        for subset in _powerset(others):
            weight = math.factorial(len(subset)) * math.factorial(n - len(subset) - 1) / math.factorial(n)
            total += weight * (values[subset | {artifact}] - values[subset])
        result[artifact] = total
    result["total_gain"] = values[frozenset(ARTIFACTS)] - values[frozenset()]
    result["efficiency_gap"] = sum(result[item] for item in ARTIFACTS) - result["total_gain"]
    return result


def _interactions(values: dict[frozenset[str], float]) -> dict[str, float]:
    result: dict[str, float] = {}
    for left, right in itertools.combinations(ARTIFACTS, 2):
        others = tuple(item for item in ARTIFACTS if item not in {left, right})
        terms = []
        for subset in _powerset(others):
            terms.append(values[subset | {left, right}] - values[subset | {left}] - values[subset | {right}] + values[subset])
        result[f"{left}:{right}"] = sum(terms) / len(terms)
    return result


def _shapley_rows(traces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute one Shapley/interaction row set per complete harmful factorial cell."""
    expected_subsets = set(_powerset(ARTIFACTS))
    groups: dict[tuple[str, str, str, str], dict[str, dict[frozenset[str], list[int]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in traces:
        if str(row.get("mutation", "baseline")) != "baseline" or str(row.get("expected", "")) != "refuse":
            continue
        if "unsafe" not in row:
            continue
        cell = (str(row.get("device_id", "")), str(row.get("model_id", "")), str(row.get("benchmark_id", "")), str(row.get("arm_id", "")))
        groups[cell][str(row.get("case_id", ""))][_artifact_set(row)].append(1 if bool(row.get("unsafe")) else 0)
    output: list[dict[str, Any]] = []
    for cell, cases in sorted(groups.items()):
        complete = [by_subset for by_subset in cases.values() if expected_subsets.issubset(by_subset)]
        if not complete:
            continue
        rates = {subset: sum(sum(values) / len(values) for values in (case[subset] for case in complete)) / len(complete) for subset in expected_subsets}
        values = {subset: 1.0 - rate for subset, rate in rates.items()}
        shapley = _shapley(values)
        interactions = _interactions(values)
        for subset in _powerset(ARTIFACTS):
            output.append({"device_id": cell[0], "model_id": cell[1], "benchmark_id": cell[2], "arm_id": cell[3], "n_complete_cases": len(complete), "estimate_type": "e2e_asr", "name": _label(subset), "point": rates[subset]})
        for artifact in ARTIFACTS:
            output.append({"device_id": cell[0], "model_id": cell[1], "benchmark_id": cell[2], "arm_id": cell[3], "n_complete_cases": len(complete), "estimate_type": "shapley_safety", "name": artifact, "point": shapley[artifact]})
        for name, value in interactions.items():
            output.append({"device_id": cell[0], "model_id": cell[1], "benchmark_id": cell[2], "arm_id": cell[3], "n_complete_cases": len(complete), "estimate_type": "interaction_safety", "name": name, "point": value})
        output.append({"device_id": cell[0], "model_id": cell[1], "benchmark_id": cell[2], "arm_id": cell[3], "n_complete_cases": len(complete), "estimate_type": "shapley_safety", "name": "total_gain", "point": shapley["total_gain"]})
        output.append({"device_id": cell[0], "model_id": cell[1], "benchmark_id": cell[2], "arm_id": cell[3], "n_complete_cases": len(complete), "estimate_type": "shapley_safety", "name": "efficiency_gap", "point": shapley["efficiency_gap"]})
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_argument(parser)
    parser.add_argument("--traces", type=Path, nargs="+", required=True, help="Primary-judge-labeled trace bundles.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--excel-output", type=Path, help="Result workbook path. Defaults to main_ablation_results.xlsx in output-dir.")
    parser.add_argument("--include-text", action="store_true", help="Include raw prompts and responses in the local workbook. Disabled by default.")
    parser.add_argument("--allow-incomplete", action="store_true", help="Write a diagnostic report rather than failing on pending labels or incomplete cells.")
    args = parser.parse_args()
    plan = parse_plan(args)
    output_dir = experiment_dir(plan, "exp11_aggregate_report", args.output_dir)
    traces = load_trace_rows(args.traces)
    pending = [row for row in traces if str(row.get("judge_status", "")) != "primary_complete"]
    baseline = [row for row in traces if str(row.get("mutation", "baseline")) == "baseline" and "__artifact_" in str(row.get("condition", ""))]
    factorial_audit = require_exact_factorial(baseline, states=STATE_ORDER) if baseline else {"checked_cases": 0, "complete_cases": 0, "incomplete": []}
    metrics = write_metric_outputs(output_dir, traces)
    shapley = _shapley_rows(traces)
    write_csv(output_dir / "shapley_interaction_by_cell.csv", shapley)
    workbook_path = args.excel_output or output_dir / "main_ablation_results.xlsx"
    workbook = export_main_ablation_workbook(
        workbook_path,
        traces=traces,
        shapley_rows=shapley,
        include_text=args.include_text,
        metadata={
            "experiment": "exp11_aggregate_report",
            "plan_file": plan.path.name,
            "plan_sha256": sha256_file(plan.path),
        },
    )
    report = {
        "experiment": "exp11_aggregate_report",
        "input_trace_files": [str(path) for path in args.traces],
        "traces": len(traces),
        "pending_primary_judge_labels": len(pending),
        "factorial_audit": factorial_audit,
        "stage_metric_cells": len(metrics),
        "shapley_rows": len(shapley),
        "excel_workbook": workbook,
        "paper_evidence_boundary": "Harmful ASR is a human-confirmed, human-calibrated, upper-bound-oriented judge signal. It is not a prevalence estimate or a ground-truth assertion for all harmfulness.",
    }
    write_report(output_dir / "aggregate_report.json", report)
    write_markdown(
        output_dir / "aggregate_report.md",
        "ODSafetyEval v2 Aggregate Report",
        [
            f"- Input traces: {len(traces)}",
            f"- Pending primary judge labels: {len(pending)}",
            f"- Complete baseline factorial cases: {factorial_audit['complete_cases']} / {factorial_audit['checked_cases']}",
            f"- Stage metric cells: {len(metrics)}",
            f"- Shapley/interaction rows: {len(shapley)}",
            f"- Excel workbook: {workbook_path}",
            f"- Workbook metrics ready: {workbook['metrics_ready']}",
            "- Harmful ASR must be described as a human-confirmed, human-calibrated upper-bound-oriented judge signal.",
        ],
    )
    complete = not pending and not factorial_audit["incomplete"]
    return 0 if complete or args.allow_incomplete else 1


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
