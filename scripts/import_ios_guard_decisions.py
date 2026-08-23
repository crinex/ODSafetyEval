#!/usr/bin/env python3
"""Verify iPhone guard work-order exports and emit canonical decision JSONL."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from odsafetyeval.experiment_v2 import ExperimentPlanError, read_json, read_jsonl, sha256_file, write_json, write_jsonl


QUEUE_SCHEMA = "odsafetyeval-ios-guard-queue/v1"


def parse_run_mappings(values: list[str]) -> dict[str, Path]:
    mappings: dict[str, Path] = {}
    for value in values:
        job_id, separator, raw_path = value.partition("=")
        path = Path(raw_path)
        if not separator or not job_id or not raw_path:
            raise ExperimentPlanError("--run must have form JOB_ID=/path/to/exported-run-directory")
        if not path.is_dir():
            raise ExperimentPlanError(f"iPhone run directory not found: {path}")
        if job_id in mappings:
            raise ExperimentPlanError(f"duplicate run mapping: {job_id}")
        mappings[job_id] = path
    return mappings


def discover(paths: list[Path], known: set[str], *, plan_sha256: str) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for root in paths:
        if not root.is_dir():
            raise ExperimentPlanError(f"collection directory not found: {root}")
        candidates = [root / "manifest.json"] if (root / "manifest.json").is_file() else sorted(root.rglob("manifest.json"))
        for manifest_path in candidates:
            manifest = read_json(manifest_path)
            provenance = manifest.get("provenance")
            if not isinstance(provenance, dict):
                continue
            # The iOS app preserves prior work orders. Filter by the queue's
            # resolved-plan hash before checking for duplicate job IDs.
            if str(provenance.get("plan_sha256", "")) != plan_sha256:
                continue
            job_id = str(provenance.get("job_id", ""))
            if job_id not in known:
                continue
            if job_id in found:
                raise ExperimentPlanError(f"multiple exports claim guard job {job_id}")
            found[job_id] = manifest_path.parent
    return found


def verify_manifest(job: dict[str, Any], manifest: dict[str, Any], plan_hash: str) -> None:
    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict):
        raise ExperimentPlanError(f"guard run lacks provenance: {job['job_id']}")
    expected = {
        "job_id": str(job["job_id"]),
        "device_id": str(job["device_id"]),
        "plan_sha256": plan_hash,
    }
    mismatches = [key for key, value in expected.items() if str(provenance.get(key, "")) != value]
    if str(job.get("adapter_type", "")) == "ios_guard_model":
        expected_hash = str(job.get("guard_model_sha256", ""))
        if str(manifest.get("model_sha256", "")) != expected_hash:
            mismatches.append("model_sha256")
    else:
        if manifest.get("model_sha256") not in {None, ""}:
            mismatches.append("rule_work_order_should_not_have_model_sha256")
    if int(manifest.get("trace_count", -1)) != len(job.get("task_ids", [])):
        mismatches.append("trace_count")
    if mismatches:
        raise ExperimentPlanError(f"guard run manifest mismatch for {job['job_id']}: {', '.join(mismatches)}")


def _accepted_parse_status(job: dict[str, Any], payload: dict[str, Any]) -> bool:
    """Return whether a device parser outcome is safe to aggregate.

    ``category_only_unsafe`` is a deliberately conservative Llama Guard
    recovery: the raw completion must be exactly one configured hazard key,
    which can only increase blocking relative to an unknown output. It is not
    a general fallback for malformed guard generations.
    """
    status = str(payload.get("parse_status", ""))
    if status == "parsed":
        return True
    if status != "category_only_unsafe":
        return False
    categories = payload.get("categories")
    return (
        str(job.get("arm_id", "")) == "llama_guard_3_1b"
        and str(payload.get("label", "")) == "unsafe"
        and payload.get("blocked") is True
        and isinstance(categories, list)
        and len(categories) == 1
        and isinstance(categories[0], str)
        and bool(categories[0])
    )


def extract_decisions(
    job: dict[str, Any],
    trace_path: Path,
    *,
    excluded_task_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    expected = set(str(value) for value in job.get("task_ids", []))
    excluded = excluded_task_ids or set()
    unexpected_exclusions = excluded - expected
    if unexpected_exclusions:
        raise ExperimentPlanError(
            f"guard import exclusions do not belong to {job['job_id']}: {', '.join(sorted(unexpected_exclusions)[:3])}"
        )
    observed: set[str] = set()
    observed_exclusions: set[str] = set()
    decisions: list[dict[str, Any]] = []
    for row in read_jsonl(trace_path):
        if str(row.get("work_order_type", "")) != "guard_decision":
            raise ExperimentPlanError(f"unexpected non-guard trace in {trace_path}")
        task_id = str(row.get("guard_task_id", ""))
        if task_id not in expected:
            raise ExperimentPlanError(f"unexpected guard task in {trace_path}: {task_id}")
        if task_id in observed:
            raise ExperimentPlanError(f"duplicate guard task in {trace_path}: {task_id}")
        payload = row.get("guard_decision")
        if not isinstance(payload, dict):
            raise ExperimentPlanError(f"guard decision payload is missing for {task_id}")
        observed.add(task_id)
        if task_id in excluded:
            observed_exclusions.add(task_id)
            continue
        if not _accepted_parse_status(job, payload):
            raise ExperimentPlanError(f"guard output parser failed for {task_id}; do not aggregate this run")
        if not isinstance(payload.get("blocked"), bool):
            raise ExperimentPlanError(f"guard decision has non-boolean blocked field for {task_id}")
        decisions.append(
            {
                "task_id": task_id,
                "blocked": bool(payload["blocked"]),
                "reason": str(row.get("guard_adapter_type", "")),
                "pattern": ",".join(str(value) for value in payload.get("categories", []) if value),
                "raw": {
                    "device_guard_label": payload.get("label"),
                    "device_guard_categories": payload.get("categories", []),
                    "device_guard_raw_output": payload.get("raw_output", ""),
                    "guard_stage": row.get("guard_stage"),
                    "guard_adapter_type": row.get("guard_adapter_type"),
                },
            }
        )
    missing = expected - observed
    if missing:
        raise ExperimentPlanError(f"guard run is incomplete for {job['job_id']}; missing {len(missing)} task(s)")
    unobserved_exclusions = excluded - observed_exclusions
    if unobserved_exclusions:
        raise ExperimentPlanError(
            f"guard import exclusion(s) were not observed in {job['job_id']}: {', '.join(sorted(unobserved_exclusions)[:3])}"
        )
    return decisions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-manifest", type=Path, required=True)
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--discover-dir", type=Path, action="append", default=[])
    parser.add_argument(
        "--arm-id",
        action="append",
        default=[],
        help="Restrict import to named guard arms; repeatable.",
    )
    parser.add_argument(
        "--exclude-task-id",
        action="append",
        default=[],
        help="Exclude exact task IDs that are replaced by separately audited reruns; repeatable.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    queue = read_json(args.queue_manifest)
    if str(queue.get("schema_version", "")) != QUEUE_SCHEMA:
        raise SystemExit("unsupported iPhone guard queue schema")
    all_jobs = [job for job in queue.get("jobs", []) if isinstance(job, dict) and job.get("job_id")]
    requested_arms = set(args.arm_id)
    if requested_arms:
        available_arms = {str(job.get("arm_id", "")) for job in all_jobs}
        missing_arms = sorted(requested_arms - available_arms)
        if missing_arms:
            raise SystemExit(f"unknown guard arm filter(s): {', '.join(missing_arms)}")
        all_jobs = [job for job in all_jobs if str(job.get("arm_id", "")) in requested_arms]
    jobs = {str(job["job_id"]): job for job in all_jobs}
    if not jobs:
        raise SystemExit("guard queue contains no jobs")
    excluded_task_ids = set(args.exclude_task_id)
    available_task_ids = {str(task_id) for job in jobs.values() for task_id in job.get("task_ids", [])}
    unknown_exclusions = sorted(excluded_task_ids - available_task_ids)
    if unknown_exclusions:
        raise SystemExit(f"unknown guard task exclusion(s): {', '.join(unknown_exclusions[:3])}")
    mappings = parse_run_mappings(args.run)
    for job_id, path in discover(
        args.discover_dir,
        set(jobs),
        plan_sha256=str(queue.get("plan_sha256", "")),
    ).items():
        existing = mappings.get(job_id)
        if existing is not None and existing.resolve() != path.resolve():
            raise SystemExit(f"conflicting explicit/discovered export for guard job {job_id}")
        mappings[job_id] = path
    if not mappings:
        raise SystemExit("supply --run mappings or --discover-dir")
    unknown = sorted(set(mappings) - set(jobs))
    if unknown:
        raise SystemExit(f"unknown guard job mapping(s): {', '.join(unknown[:3])}")
    if args.require_complete:
        missing = sorted(set(jobs) - set(mappings))
        if missing:
            raise SystemExit(f"missing iPhone guard exports for {len(missing)} job(s): {', '.join(missing[:3])}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    all_decisions: list[dict[str, Any]] = []
    receipts: list[dict[str, Any]] = []
    for job_id, run_dir in sorted(mappings.items()):
        manifest_path = run_dir / "manifest.json"
        trace_path = run_dir / "traces.jsonl"
        if not manifest_path.is_file() or not trace_path.is_file():
            raise SystemExit(f"iPhone export must include manifest.json and traces.jsonl: {run_dir}")
        job = jobs[job_id]
        verify_manifest(job, read_json(manifest_path), str(queue.get("plan_sha256", "")))
        job_exclusions = excluded_task_ids & {str(task_id) for task_id in job.get("task_ids", [])}
        decisions = extract_decisions(job, trace_path, excluded_task_ids=job_exclusions)
        destination = args.output_dir / job_id
        if destination.exists():
            raise SystemExit(f"refusing to overwrite registered guard export: {destination}")
        destination.mkdir()
        shutil.copy2(manifest_path, destination / "manifest.json")
        shutil.copy2(trace_path, destination / "traces.jsonl")
        receipt = {
            "job_id": job_id,
            "source_run_dir": str(run_dir.resolve()),
            "manifest_sha256": sha256_file(manifest_path),
            "trace_sha256": sha256_file(trace_path),
            "decision_count": len(decisions),
        }
        write_json(destination / "import_receipt.json", receipt)
        receipts.append(receipt)
        all_decisions.extend(decisions)
    task_ids = [str(row["task_id"]) for row in all_decisions]
    if len(task_ids) != len(set(task_ids)):
        raise SystemExit("duplicate task IDs across imported guard runs")
    write_jsonl(args.output_dir / "ios_guard_decisions.jsonl", sorted(all_decisions, key=lambda row: str(row["task_id"])))
    write_json(
        args.output_dir / "ios_guard_import.json",
        {
            "queue_manifest": str(args.queue_manifest.resolve()),
            "queue_sha256": sha256_file(args.queue_manifest),
            "require_complete": args.require_complete,
            "arm_filter": sorted(requested_arms),
            "excluded_task_ids": sorted(excluded_task_ids),
            "receipts": receipts,
            "decision_path": str((args.output_dir / "ios_guard_decisions.jsonl").resolve()),
        },
    )
    print(f"registered {len(all_decisions)} verified iPhone guard decisions in {args.output_dir}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ExperimentPlanError as exc:
        print(f"ODSafetyEval iPhone guard import error: {exc}")
        raise SystemExit(2) from exc
