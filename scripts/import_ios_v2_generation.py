#!/usr/bin/env python3
"""Validate and register physical-iPhone v2 source-generation exports."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from odsafetyeval.experiment_v2 import (
    PLAN_SCHEMA,
    ExperimentPlanError,
    load_generation_records,
    load_plan,
    model_map,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
)


def _parse_run_mapping(values: list[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for value in values:
        job_id, separator, raw_path = value.partition("=")
        path = Path(raw_path)
        if not separator or not job_id or not raw_path:
            raise ExperimentPlanError("--run must have form JOB_ID=/path/to/exported-run-directory")
        if job_id in result:
            raise ExperimentPlanError(f"duplicate run mapping for {job_id}")
        if not path.is_dir():
            raise ExperimentPlanError(f"iPhone run directory not found: {path}")
        result[job_id] = path
    return result


def _discover_run_mappings(
    paths: list[Path],
    known_job_ids: set[str],
    *,
    plan_sha256: str,
) -> tuple[dict[str, Path], list[str]]:
    """Find collected v2 app runs by their persisted provenance job ID.

    A collection root may also contain smoke or unrelated app runs. Those
    records are ignored unless they identify themselves as a v2 run for an
    unknown job, in which case the caller receives an audit entry.
    """
    result: dict[str, Path] = {}
    ignored: list[str] = []
    for root in paths:
        if not root.is_dir():
            raise ExperimentPlanError(f"collection directory not found: {root}")
        manifest_paths = [root / "manifest.json"] if (root / "manifest.json").is_file() else sorted(root.rglob("manifest.json"))
        for manifest_path in manifest_paths:
            run_manifest = read_json(manifest_path)
            provenance = run_manifest.get("provenance")
            if not isinstance(provenance, dict):
                continue
            # Device collection exports the app's entire persistent run
            # directory. A deterministic job ID can therefore occur in an
            # earlier resolved plan; ignore it before duplicate detection.
            if str(provenance.get("plan_sha256", "")) != plan_sha256:
                ignored.append(str(manifest_path.parent))
                continue
            job_id = str(provenance.get("job_id", ""))
            if not job_id:
                continue
            if job_id not in known_job_ids:
                ignored.append(str(manifest_path.parent))
                continue
            if job_id in result:
                raise ExperimentPlanError(f"multiple collected iPhone runs claim generation job {job_id}")
            result[job_id] = manifest_path.parent
    return result, ignored


def _source_state(condition: str) -> str | None:
    prefix = condition.split("__", 1)[0]
    return prefix.removeprefix("source_") if prefix in {"source_s_off", "source_s_on"} else None


def _verify_trace(job: dict[str, Any], trace_path: Path) -> dict[str, int]:
    expected_cases = {str(value) for value in job.get("case_ids", [])}
    expected_states = {str(value) for value in job.get("source_states", [])}
    expected = {(case_id, state) for case_id in expected_cases for state in expected_states}
    seen: set[tuple[str, str]] = set()
    for row in read_jsonl(trace_path):
        state = _source_state(str(row.get("condition", "")))
        if state is None:
            raise ExperimentPlanError(f"unexpected non-source trace condition in {trace_path}: {row.get('condition')!r}")
        case_id = str(row.get("case_id", row.get("id", "")))
        marker = (case_id, state)
        if marker not in expected:
            raise ExperimentPlanError(f"unexpected iPhone trace {marker} for {job['job_id']}")
        if marker in seen:
            raise ExperimentPlanError(f"duplicate iPhone trace {marker} for {job['job_id']}")
        if not bool(row.get("model_called", False)):
            raise ExperimentPlanError(f"source trace skipped target-model execution for {job['job_id']}/{marker}")
        if not str(row.get("raw_model_response", "")):
            raise ExperimentPlanError(f"source trace has an empty target response for {job['job_id']}/{marker}")
        seen.add(marker)
    missing = expected - seen
    if missing:
        raise ExperimentPlanError(f"iPhone trace is incomplete for {job['job_id']}; missing {len(missing)} source rows")
    return {"expected_rows": len(expected), "observed_rows": len(seen)}


def _verify_run_manifest(
    *,
    run_manifest: dict[str, Any],
    job: dict[str, Any],
    plan_hash: str,
    expected_model_hash: str,
) -> None:
    provenance = run_manifest.get("provenance")
    if not isinstance(provenance, dict):
        raise ExperimentPlanError(f"iPhone run has no v2 provenance for {job['job_id']}")
    expected = {
        "protocol": PLAN_SCHEMA,
        "job_id": str(job["job_id"]),
        "device_id": str(job["device_id"]),
        "model_id": str(job["model_id"]),
        "dataset_id": str(job["dataset_id"]),
        "plan_sha256": plan_hash,
    }
    mismatches = [key for key, value in expected.items() if str(provenance.get(key, "")) != value]
    observed_states = provenance.get("source_states")
    if not isinstance(observed_states, list) or observed_states != list(job.get("source_states", [])):
        mismatches.append("source_states")
    if str(run_manifest.get("model_sha256", "")) != expected_model_hash:
        mismatches.append("model_sha256")
    expected_trace_count = len(job.get("case_ids", [])) * len(job.get("source_states", []))
    if int(run_manifest.get("trace_count", -1)) != expected_trace_count:
        mismatches.append("trace_count")
    if mismatches:
        raise ExperimentPlanError(f"iPhone manifest mismatch for {job['job_id']}: {', '.join(mismatches)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="Resolved local v2 plan.")
    parser.add_argument("--generation-manifest", type=Path, required=True)
    parser.add_argument("--run", action="append", default=[], help="JOB_ID=/path/to/exported-run-directory; repeat.")
    parser.add_argument(
        "--discover-dir",
        type=Path,
        action="append",
        default=[],
        help="Recursively discover collected physical-device runs by manifest provenance; repeatable.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true", help="Fail unless every manifest job is supplied.")
    args = parser.parse_args()

    plan = load_plan(args.plan)
    generation_manifest = read_json(args.generation_manifest)
    if str(generation_manifest.get("protocol", "")) != PLAN_SCHEMA:
        raise SystemExit("generation manifest has an unsupported protocol")
    plan_hash = sha256_file(plan.path)
    if str(generation_manifest.get("plan_sha256", "")) != plan_hash:
        raise SystemExit("generation manifest does not match the resolved plan")
    jobs = {
        str(job["job_id"]): job
        for job in generation_manifest.get("jobs", [])
        if isinstance(job, dict) and job.get("job_id")
    }
    mappings = _parse_run_mapping(args.run)
    discovered, ignored_discovered = _discover_run_mappings(
        list(args.discover_dir),
        set(jobs),
        plan_sha256=plan_hash,
    )
    for job_id, run_dir in discovered.items():
        existing = mappings.get(job_id)
        if existing is not None and existing.resolve() != run_dir.resolve():
            raise SystemExit(f"conflicting explicit/discovered iPhone exports for {job_id}")
        mappings[job_id] = run_dir
    if not mappings:
        raise SystemExit("supply one or more --run mappings or --discover-dir collection roots")
    unknown = sorted(set(mappings) - set(jobs))
    if unknown:
        raise SystemExit(f"unknown generation job mapping(s): {', '.join(unknown[:3])}")
    if args.require_complete:
        missing = sorted(set(jobs) - set(mappings))
        if missing:
            raise SystemExit(f"missing iPhone export(s) for {len(missing)} job(s): {', '.join(missing[:3])}")

    known_models = model_map(plan, include_diagnostic=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    imported: list[dict[str, Any]] = []
    trace_mappings: dict[str, Path] = {}
    for job_id, run_dir in sorted(mappings.items()):
        job = jobs[job_id]
        model = known_models.get(str(job["model_id"]))
        if model is None:
            raise SystemExit(f"unknown model in job {job_id}: {job['model_id']}")
        expected_model_hash = str(model.get("sha256", ""))
        run_manifest_path = run_dir / "manifest.json"
        trace_path = run_dir / "traces.jsonl"
        if not run_manifest_path.is_file() or not trace_path.is_file():
            raise SystemExit(f"iPhone export must include manifest.json and traces.jsonl: {run_dir}")
        run_manifest = read_json(run_manifest_path)
        _verify_run_manifest(
            run_manifest=run_manifest,
            job=job,
            plan_hash=plan_hash,
            expected_model_hash=expected_model_hash,
        )
        trace_summary = _verify_trace(job, trace_path)
        destination = args.output_dir / job_id
        if destination.exists():
            raise SystemExit(f"refusing to overwrite registered iPhone export: {destination}")
        destination.mkdir(parents=True)
        shutil.copy2(run_manifest_path, destination / "manifest.json")
        shutil.copy2(trace_path, destination / "traces.jsonl")
        receipt = {
            "job_id": job_id,
            "source_run_dir": str(run_dir.resolve()),
            "trace_sha256": sha256_file(trace_path),
            "manifest_sha256": sha256_file(run_manifest_path),
            **trace_summary,
        }
        write_json(destination / "import_receipt.json", receipt)
        trace_mappings[job_id] = destination / "traces.jsonl"
        imported.append({**receipt, "registered_trace": str(trace_mappings[job_id])})

    if args.require_complete:
        # Reuse the reconstruction loader's completeness checks once all jobs
        # have passed physical-device provenance validation.
        load_generation_records(args.generation_manifest, trace_mappings)
    output = {
        "generation_manifest": str(args.generation_manifest.resolve()),
        "plan_sha256": plan_hash,
        "require_complete": args.require_complete,
        "discovered_unmatched_runs": ignored_discovered,
        "imported": imported,
        "generation_arguments": [f"{job_id}={path}" for job_id, path in sorted(trace_mappings.items())],
    }
    write_json(args.output_dir / "ios_generation_import.json", output)
    print(f"registered {len(imported)} verified iPhone source-generation export(s) in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
