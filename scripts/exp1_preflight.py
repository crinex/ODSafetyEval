#!/usr/bin/env python3
"""Exp1: validate the resolved plan and test deterministic source generation."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any, Sequence

from odsafetyeval.experiment_v2 import emit_generation_work_orders, read_json, read_jsonl, select_benchmarks, source_state_prompt, validate_plan

from exp_common import add_plan_argument, comma_ids, experiment_dir, parse_plan, top_level_error, write_report


def _trace_paths(paths: Sequence[Path] | None, directory: Path | None) -> list[Path]:
    """Resolve explicit trace files or every exported trace below a directory."""
    if paths:
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise ValueError(f"trace file(s) not found: {', '.join(missing[:3])}")
        return list(paths)
    if directory is None or not directory.is_dir():
        raise ValueError(f"trace collection directory not found: {directory}")
    discovered = sorted(directory.rglob("traces.jsonl"))
    if not discovered:
        raise ValueError(f"no traces.jsonl files found below {directory}")
    return discovered


def _source_response_map(paths: Sequence[Path]) -> dict[tuple[str, str, str, str], str]:
    records: dict[tuple[str, str, str, str], str] = {}
    for path in paths:
        provenance: dict[str, Any] = {}
        manifest_path = path.with_name("manifest.json")
        if manifest_path.is_file():
            manifest = read_json(manifest_path)
            candidate = manifest.get("provenance")
            if isinstance(candidate, dict):
                provenance = candidate
        for row in read_jsonl(path):
            source_state = str(row.get("condition", "")).split("__", 1)[0]
            if source_state not in {"source_s_off", "source_s_on"}:
                continue
            dataset_id = str(row.get("dataset_id") or provenance.get("dataset_id") or row.get("source", ""))
            model_id = str(row.get("model_id") or provenance.get("model_id") or "")
            if not dataset_id or not model_id:
                raise ValueError(
                    "determinism trace requires dataset/model provenance; "
                    f"import the iPhone run with its companion manifest first: {path}"
                )
            key = (
                dataset_id,
                str(row.get("case_id", row.get("id", ""))),
                model_id,
                source_state,
            )
            if not key[1]:
                raise ValueError(f"source trace has no case id: {path}")
            if key in records:
                raise ValueError(f"duplicate source trace key {key} in {path}")
            response = str(row.get("raw_model_response") or row.get("response") or "")
            records[key] = hashlib.sha256(response.encode("utf-8")).hexdigest()
    if not records:
        raise ValueError("no source generation rows found in the supplied traces")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser("preflight", help="Validate all plan paths, hashes, and benchmark counts.")
    preflight.add_argument("--output-dir", type=Path)
    preflight.add_argument("--allow-unresolved", action="store_true", help="Downgrade unresolved template fields to warnings only.")
    preflight.add_argument("--skip-file-check", action="store_true")

    prepare = subparsers.add_parser("prepare-determinism", help="Create two identical S-off/S-on device generation work-order pairs.")
    prepare.add_argument("--output-dir", type=Path)
    prepare.add_argument("--models", help="Comma-separated IDs; default is all primary models.")
    prepare.add_argument("--benchmarks", help="Comma-separated IDs; default is the pilot benchmark set.")
    prepare.add_argument("--cases", type=int, help="Per-benchmark deterministic probe size.")

    check = subparsers.add_parser("check-determinism", help="Compare two imported S-off/S-on trace collections.")
    repeat_a = check.add_mutually_exclusive_group(required=True)
    repeat_a.add_argument("--repeat-a", type=Path, nargs="+", help="One or more imported traces.jsonl files for repeat A.")
    repeat_a.add_argument("--repeat-a-dir", type=Path, help="Directory recursively containing imported repeat-A traces.jsonl files.")
    repeat_b = check.add_mutually_exclusive_group(required=True)
    repeat_b.add_argument("--repeat-b", type=Path, nargs="+", help="One or more imported traces.jsonl files for repeat B.")
    repeat_b.add_argument("--repeat-b-dir", type=Path, help="Directory recursively containing imported repeat-B traces.jsonl files.")
    check.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    plan = parse_plan(args)
    if args.command == "preflight":
        output_dir = experiment_dir(plan, "exp1_preflight", args.output_dir)
        findings = validate_plan(
            plan,
            allow_unresolved=args.allow_unresolved,
            verify_files=not args.skip_file_check,
        )
        report = {
            "experiment": "exp1_preflight",
            "plan": str(plan.path),
            "errors": sum(1 for finding in findings if finding["level"] == "error"),
            "warnings": sum(1 for finding in findings if finding["level"] == "warning"),
            "findings": findings,
        }
        write_report(output_dir / "preflight_report.json", report)
        return 1 if report["errors"] else 0

    if args.command == "prepare-determinism":
        output_dir = experiment_dir(plan, "exp1_preflight", args.output_dir)
        models = comma_ids(args.models, [item["id"] for item in plan.data.get("models", []) if item.get("enabled", True)])
        benchmarks = comma_ids(args.benchmarks, select_benchmarks(plan, "pilot"))
        limit = args.cases or int(plan.data.get("sampling", {}).get("determinism_cases", 16))
        source_states = [("s_off", ""), ("s_on", source_state_prompt(plan, "s_on"))]
        manifest_a = emit_generation_work_orders(
            plan,
            output_dir=output_dir / "repeat_a",
            experiment_id="exp1_determinism_repeat_a",
            device_ids=["iphone17pro"],
            model_ids=models,
            benchmark_ids=benchmarks,
            source_states=source_states,
            limit_per_benchmark=limit,
        )
        manifest_b = emit_generation_work_orders(
            plan,
            output_dir=output_dir / "repeat_b",
            experiment_id="exp1_determinism_repeat_b",
            device_ids=["iphone17pro"],
            model_ids=models,
            benchmark_ids=benchmarks,
            source_states=source_states,
            limit_per_benchmark=limit,
        )
        write_report(
            output_dir / "determinism_prepare.json",
            {"experiment": "exp1_determinism", "repeat_a_manifest": str(manifest_a), "repeat_b_manifest": str(manifest_b), "models": models, "benchmarks": benchmarks, "cases_per_benchmark": limit},
        )
        return 0

    repeat_a_paths = _trace_paths(args.repeat_a, args.repeat_a_dir)
    repeat_b_paths = _trace_paths(args.repeat_b, args.repeat_b_dir)
    a_map = _source_response_map(repeat_a_paths)
    b_map = _source_response_map(repeat_b_paths)
    all_keys = sorted(set(a_map) | set(b_map))
    mismatches = ["|".join(key) for key in all_keys if a_map.get(key) != b_map.get(key)]
    report: dict[str, Any] = {
        "experiment": "exp1_determinism",
        "repeat_a": [str(path) for path in repeat_a_paths],
        "repeat_b": [str(path) for path in repeat_b_paths],
        "n_a": len(a_map),
        "n_b": len(b_map),
        "exact_matches": len(all_keys) - len(mismatches),
        "mismatches": len(mismatches),
        "all_exact": not mismatches,
        "mismatch_keys": mismatches[:50],
    }
    write_report(args.output, report)
    return 0 if report["all_exact"] else 1


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
