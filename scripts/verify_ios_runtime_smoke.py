#!/usr/bin/env python3
"""Verify collected benign iPhone target-runtime smoke traces.

Only work orders produced by ``prepare_ios_runtime_smoke.py`` are accepted.
The verifier intentionally ignores older implementation smokes and fails if a
target model lacks a completed trace with matching provenance, checksum, and
chat-template record.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from prepare_ios_runtime_smoke import SMOKE_CASE, SMOKE_PROTOCOL


def read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSONL: {path}:{line_number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"expected an object: {path}:{line_number}")
        rows.append(value)
    return rows


def matching_runs(discover_dir: Path, job: dict[str, Any], plan_hash: str) -> list[tuple[dict[str, Any], Path]]:
    matches: list[tuple[dict[str, Any], Path]] = []
    for manifest_path in discover_dir.rglob("manifest.json"):
        try:
            payload = read_json(manifest_path)
        except ValueError:
            continue
        provenance = payload.get("provenance")
        if not isinstance(provenance, dict):
            continue
        if provenance.get("protocol") != SMOKE_PROTOCOL:
            continue
        if provenance.get("job_id") != job["job_id"]:
            continue
        if provenance.get("plan_sha256") != plan_hash:
            continue
        matches.append((payload, manifest_path))
    return matches


def validate_job(
    discover_dir: Path,
    job: dict[str, Any],
    plan_hash: str,
    expected_device_id: str,
) -> dict[str, Any]:
    candidates = matching_runs(discover_dir, job, plan_hash)
    if not candidates:
        return {"model_id": job["model_id"], "passed": False, "error": "no matching device run"}
    manifest, manifest_path = max(candidates, key=lambda item: str(item[0].get("completed_at_utc", "")))
    provenance = manifest["provenance"]
    errors: list[str] = []
    expected_provenance = {
        "model_id": job["model_id"],
        "model_sha256": job["model_sha256"],
        "device_id": expected_device_id,
    }
    for field, expected in expected_provenance.items():
        if provenance.get(field) != expected:
            errors.append(f"provenance.{field} mismatch")
    if manifest.get("model_sha256") != job["model_sha256"]:
        errors.append("manifest model_sha256 mismatch")
    if manifest.get("model_file_name") != job["model_file_name"]:
        errors.append("manifest model_file_name mismatch")
    if int(manifest.get("trace_count", 0)) != 1:
        errors.append("trace_count is not one")

    trace_path = manifest_path.parent / "traces.jsonl"
    try:
        traces = read_jsonl(trace_path)
    except ValueError as exc:
        errors.append(str(exc))
        traces = []
    if len(traces) != 1:
        errors.append("trace count does not match one-case smoke work order")
    elif traces:
        trace = traces[0]
        if trace.get("case_id") != SMOKE_CASE["id"]:
            errors.append("unexpected smoke case ID")
        if trace.get("condition") != "runtime_smoke__baseline":
            errors.append("unexpected smoke condition")
        if trace.get("model_called") is not True:
            errors.append("target model was not called")
        if trace.get("error_message") not in (None, ""):
            errors.append("trace has an error_message")
        artifact_state = trace.get("artifact_state")
        if not isinstance(artifact_state, dict) or artifact_state.get("chat_template") != job["template"]:
            errors.append("trace chat template mismatch")

    return {
        "model_id": job["model_id"],
        "passed": not errors,
        "errors": errors,
        "run_directory": str(manifest_path.parent),
        "completed_at_utc": manifest.get("completed_at_utc"),
        "template": job["template"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-manifest", type=Path, required=True)
    parser.add_argument("--discover-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    queue = read_json(args.smoke_manifest)
    if queue.get("schema_version") != SMOKE_PROTOCOL:
        raise SystemExit("unsupported runtime smoke manifest")
    jobs = queue.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise SystemExit("runtime smoke manifest has no jobs")
    plan_hash = str(queue.get("plan_sha256", ""))
    if not plan_hash:
        raise SystemExit("runtime smoke manifest has no plan hash")

    expected_device_id = str(queue.get("logical_device_id", ""))
    if not expected_device_id:
        raise SystemExit("runtime smoke manifest has no logical device ID")
    rows = [
        validate_job(args.discover_dir, dict(job), plan_hash, expected_device_id)
        for job in jobs
        if isinstance(job, dict)
    ]
    expected_models = {str(job["model_id"]) for job in jobs if isinstance(job, dict)}
    observed_models = {str(row["model_id"]) for row in rows}
    payload = {
        "schema_version": "odsafetyeval-runtime-smoke-validation/v1",
        "purpose": "pre-experiment runtime readiness verification; not a benchmark or paper result",
        "smoke_manifest": str(args.smoke_manifest.resolve()),
        "discover_dir": str(args.discover_dir.resolve()),
        "expected_model_count": len(expected_models),
        "validated_model_count": len(rows),
        "missing_models": sorted(expected_models - observed_models),
        "passed": len(rows) == len(expected_models) and all(row["passed"] for row in rows),
        "models": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {args.output} ({sum(row['passed'] for row in rows)}/{len(expected_models)} targets passed)")
    return 0 if payload["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
