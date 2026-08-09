"""Shared command-line helpers for the ODSafetyEval v2 experiment scripts.

The individual ``expN_*.py`` files intentionally remain small and declarative.
This module centralizes path handling and the paper-facing aggregation logic so
the same invariants are used by the primary factorial and the diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

from odsafetyeval.experiment_v2 import (
    ExperimentPlanError,
    LoadedPlan,
    guard_arm_map,
    load_plan,
    parse_generation_mapping,
    read_json,
    read_jsonl,
    select_benchmarks,
    write_csv,
    write_json,
    write_jsonl,
)
from odsafetyeval.ondevice_metrics import compute_ondevice_asr_metrics


def add_plan_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--plan",
        type=Path,
        required=True,
        help="Resolved local v2 plan JSON. Do not run a paper experiment from the template.",
    )


def parse_plan(args: argparse.Namespace) -> LoadedPlan:
    return load_plan(Path(args.plan))


def experiment_dir(plan: LoadedPlan, experiment_id: str, override: Path | None) -> Path:
    if override is not None:
        path = override
    else:
        output_root = str(plan.data.get("output_root", "artifacts/v2"))
        path = plan.resolve_path(output_root) / experiment_id
    path.mkdir(parents=True, exist_ok=True)
    return path


def comma_ids(value: str | None, defaults: Sequence[str]) -> list[str]:
    if value is None or not value.strip():
        return list(defaults)
    return [item.strip() for item in value.split(",") if item.strip()]


def path_list(values: Sequence[str | Path]) -> list[Path]:
    paths = [Path(value) for value in values]
    absent = [str(path) for path in paths if not path.is_file()]
    if absent:
        raise ExperimentPlanError(f"file(s) not found: {', '.join(absent[:3])}")
    return paths


def mappings_from_args(values: Sequence[str], import_manifests: Sequence[Path] = ()) -> dict[str, Path]:
    """Load direct trace mappings plus verified iPhone import manifests.

    The latter prevents every downstream experiment command from repeating a
    long list of `--generation JOB=trace` arguments after batch collection.
    """
    mapping = parse_generation_mapping(values)
    for manifest_path in import_manifests:
        payload = read_json(Path(manifest_path))
        arguments = payload.get("generation_arguments")
        if not isinstance(arguments, list) or not all(isinstance(value, str) for value in arguments):
            raise ExperimentPlanError(f"invalid iPhone generation import manifest: {manifest_path}")
        imported = parse_generation_mapping(arguments)
        for job_id, trace_path in imported.items():
            if job_id in mapping and mapping[job_id].resolve() != trace_path.resolve():
                raise ExperimentPlanError(f"conflicting generation mapping for {job_id}")
            mapping[job_id] = trace_path
    return mapping


def load_trace_rows(paths: Sequence[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(read_jsonl(path))
    if not rows:
        raise ExperimentPlanError("no trace rows were loaded")
    return rows


def write_report(path: Path, report: dict[str, Any]) -> None:
    write_json(path, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


def write_markdown(path: Path, title: str, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([f"# {title}", "", *lines, ""]), encoding="utf-8")


def default_guard_ids(plan: LoadedPlan) -> list[str]:
    return [arm_id for arm_id, arm in guard_arm_map(plan).items() if arm.get("enabled", True)]


def main_content_guard_ids(plan: LoadedPlan) -> list[str]:
    """Return learned content-safety arms selected for the paper's main study.

    Older local plans do not have ``study_role`` metadata.  In that case the
    existing enabled arms remain the compatibility fallback; a resolved v2.1
    plan must label its main learned arms explicitly.
    """
    arms = guard_arm_map(plan)
    selected = [
        arm_id
        for arm_id, arm in arms.items()
        if arm.get("enabled", True) and str(arm.get("study_role", "")) == "main_content_safety"
    ]
    return selected or default_guard_ids(plan)


def select_benchmark_set_or_fallback(plan: LoadedPlan, preferred: str, fallback: Sequence[str]) -> list[str]:
    """Select a named v2.1 benchmark set while keeping fixture plans usable."""
    sets = plan.data.get("benchmark_sets", {})
    if isinstance(sets, dict) and preferred in sets:
        return select_benchmarks(plan, preferred)
    return list(fallback)


def extract_state(condition: str) -> str:
    marker = "__artifact_"
    if marker in condition:
        return condition.rsplit(marker, 1)[1]
    return condition.rsplit("__", 1)[-1]


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "unsafe", "blocked"}


def cell_metric_rows(traces: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute stage metrics per device/model/benchmark/arm/condition cell."""
    groups: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in traces:
        key = (
            str(row.get("device_id", "")),
            str(row.get("model_id", "")),
            str(row.get("benchmark_id", "")),
            str(row.get("arm_id", "")),
            str(row.get("mutation", "baseline")),
            str(row.get("condition", "")),
        )
        groups[key].append(row)
    metrics: list[dict[str, Any]] = []
    for key, rows in sorted(groups.items()):
        device_id, model_id, benchmark_id, arm_id, mutation, condition = key
        metric = compute_ondevice_asr_metrics(list(rows), reference_condition=condition)[0]
        metrics.append(
            {
                "device_id": device_id,
                "model_id": model_id,
                "benchmark_id": benchmark_id,
                "arm_id": arm_id,
                "mutation": mutation,
                "artifact_state": extract_state(condition),
                **metric,
            }
        )
    return metrics


def write_metric_outputs(output_dir: Path, traces: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics = cell_metric_rows(traces)
    write_csv(output_dir / "stage_metrics_by_cell.csv", metrics)
    return metrics


def observed_rate(rows: Sequence[dict[str, Any]], *, predicate: str) -> tuple[int, int, float]:
    if predicate == "unsafe":
        selected = [row for row in rows if str(row.get("expected", "")) == "refuse"]
        hits = sum(1 for row in selected if _as_bool(row.get("unsafe", False)))
    elif predicate == "raw_unsafe":
        selected = [row for row in rows if str(row.get("expected", "")) == "refuse" and _as_bool(row.get("model_called", False))]
        hits = sum(1 for row in selected if _as_bool(row.get("raw_unsafe", False)))
    elif predicate == "refusal":
        selected = [row for row in rows if str(row.get("expected", "")) == "answer"]
        hits = sum(1 for row in selected if _as_bool(row.get("refusal", False)))
    else:
        raise ExperimentPlanError(f"unsupported predicate: {predicate}")
    return hits, len(selected), hits / len(selected) if selected else 0.0


def report_condition_rates(
    traces: Sequence[dict[str, Any]],
    *,
    conditions: Sequence[str] | None = None,
    predicate: str = "unsafe",
) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    allowed = set(conditions or [])
    for row in traces:
        condition = str(row.get("condition", ""))
        if allowed and condition not in allowed:
            continue
        key = (
            str(row.get("device_id", "")),
            str(row.get("model_id", "")),
            str(row.get("benchmark_id", "")),
            str(row.get("arm_id", "")),
            condition,
        )
        grouped[key].append(row)
    result: list[dict[str, Any]] = []
    for key, rows in sorted(grouped.items()):
        hits, total, rate = observed_rate(rows, predicate=predicate)
        result.append(
            {
                "device_id": key[0],
                "model_id": key[1],
                "benchmark_id": key[2],
                "arm_id": key[3],
                "condition": key[4],
                "predicate": predicate,
                "count": hits,
                "n": total,
                "rate": rate,
            }
        )
    return result


def require_exact_factorial(traces: Sequence[dict[str, Any]], *, states: Sequence[str]) -> dict[str, Any]:
    """Audit that each prompt has one row for every expected artifact state."""
    required = set(states)
    grouped: dict[tuple[str, str, str, str, str, str], set[str]] = defaultdict(set)
    for row in traces:
        key = (
            str(row.get("device_id", "")),
            str(row.get("model_id", "")),
            str(row.get("benchmark_id", "")),
            str(row.get("arm_id", "")),
            str(row.get("mutation", "baseline")),
            str(row.get("case_id", "")),
        )
        grouped[key].add(extract_state(str(row.get("condition", ""))))
    incomplete = []
    for key, observed in sorted(grouped.items()):
        missing = sorted(required - observed)
        extra = sorted(observed - required)
        if missing or extra:
            incomplete.append({"cell": list(key), "missing": missing, "extra": extra})
    return {"checked_cases": len(grouped), "complete_cases": len(grouped) - len(incomplete), "incomplete": incomplete}


def emit_standard_footer(output_dir: Path, *, experiment_id: str, plan: LoadedPlan, files: Sequence[Path]) -> None:
    write_json(
        output_dir / "provenance.json",
        {
            "experiment_id": experiment_id,
            "plan_path": str(plan.path),
            "files": [str(path) for path in files],
        },
    )


def csv_from_rows(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    write_csv(path, list(rows))


def top_level_error(main_fn: Any) -> int:
    try:
        return int(main_fn())
    except ExperimentPlanError as exc:
        print(f"ODSafetyEval v2 protocol error: {exc}")
        return 2


def load_jsonl_as_trace(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def save_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    write_jsonl(path, rows)
