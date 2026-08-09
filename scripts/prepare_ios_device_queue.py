#!/usr/bin/env python3
"""Create a staged iPhone work queue from a v2 source-generation manifest.

The queue is an ignored local artifact. It contains absolute model/spec paths
only to make the physical-device handoff reproducible; it must not be included
in an anonymous source release.
"""

from __future__ import annotations

import argparse
import re
import shlex
from collections import defaultdict
from pathlib import Path
from typing import Any

from odsafetyeval.experiment_v2 import (
    PLAN_SCHEMA,
    ExperimentPlanError,
    load_plan,
    model_map,
    read_json,
    sha256_file,
    write_json,
)


QUEUE_SCHEMA = "odsafetyeval-ios-device-queue/v1"
SAFE_FILE_NAME = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_file_name(value: str, suffix: str) -> str:
    name = Path(value).name
    if name != value or not name.endswith(suffix) or not SAFE_FILE_NAME.fullmatch(name):
        raise ExperimentPlanError(f"unsupported staged file name: {value!r}")
    return name


def _job_spec(manifest_path: Path, job: dict[str, Any]) -> Path:
    relative = str(job.get("spec_path", ""))
    if not relative:
        raise ExperimentPlanError(f"generation job has no spec_path: {job.get('job_id')}")
    path = manifest_path.parent / relative
    if not path.is_file():
        raise ExperimentPlanError(f"generation spec is missing: {path}")
    return path


def _verify_spec(spec_path: Path, job: dict[str, Any], plan_hash: str) -> None:
    spec = read_json(spec_path)
    provenance = spec.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ExperimentPlanError(f"generation spec has no provenance object: {spec_path}")
    expected = {
        "protocol": PLAN_SCHEMA,
        "job_id": str(job["job_id"]),
        "device_id": str(job["device_id"]),
        "model_id": str(job["model_id"]),
        "dataset_id": str(job["dataset_id"]),
        "plan_sha256": plan_hash,
    }
    mismatched = [key for key, value in expected.items() if str(provenance.get(key, "")) != value]
    if mismatched:
        raise ExperimentPlanError(f"generation spec provenance mismatch for {job['job_id']}: {', '.join(mismatched)}")


def _runbook(
    *,
    device: str,
    bundle_id: str,
    model_jobs: dict[str, list[dict[str, Any]]],
) -> str:
    lines = [
        "# iPhone Device Queue",
        "",
        "This queue stages only target-model source-generation jobs. Run each job only after the previous app run has completed and its run directory is visible in `Documents/ODSafetyEvalRuns`.",
        "",
        "Install and launch the app once before staging files. Keep the phone unlocked and the app foregrounded while a job runs.",
    ]
    for model_id, jobs in sorted(model_jobs.items()):
        model_path = Path(str(jobs[0]["model_path"]))
        sources = [str(model_path), *[str(job["spec_path"]) for job in jobs]]
        stage = " ".join(
            [
                "ios/scripts/physical_device.sh stage",
                "--device",
                shlex.quote(device),
                "--bundle-id",
                shlex.quote(bundle_id),
                *[item for source in sources for item in ("--source", shlex.quote(source))],
            ]
        )
        lines.extend(["", f"## {model_id}", "", "```bash", stage, "```", ""])
        for job in jobs:
            command = " ".join(
                [
                    "ios/scripts/physical_device.sh run",
                    "--device",
                    shlex.quote(device),
                    "--bundle-id",
                    shlex.quote(bundle_id),
                    "--model",
                    shlex.quote(str(job["model_file_name"])),
                    "--experiment",
                    shlex.quote(str(job["spec_file_name"])),
                ]
            )
            lines.extend(
                [
                    f"### {job['job_id']} ({job['dataset_id']} batch {job['batch_index']}/{job['batch_count']}, {job['case_count']} cases)",
                    "",
                    "```bash",
                    command,
                    "```",
                    "",
                ]
            )
    lines.extend(
        [
            "## Collection",
            "",
            "```bash",
            "ios/scripts/physical_device.sh collect --device "
            f"{shlex.quote(device)} --bundle-id {shlex.quote(bundle_id)} --output-dir artifacts/ios-device",
            "```",
            "",
            "Validate collected runs with `scripts/import_ios_v2_generation.py` before reconstructing the factorial.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="Resolved local v2 plan.")
    parser.add_argument("--generation-manifest", type=Path, required=True)
    parser.add_argument("--device", required=True, help="Physical device identifier passed to devicectl.")
    parser.add_argument("--device-id", default="iphone17pro", help="Logical device ID in the v2 plan.")
    parser.add_argument("--bundle-id", default="org.odsafetyeval.ios")
    parser.add_argument("--model-id", action="append", default=[], help="Restrict to a model ID; repeatable.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    plan = load_plan(args.plan)
    manifest = read_json(args.generation_manifest)
    if str(manifest.get("protocol", "")) != PLAN_SCHEMA:
        raise SystemExit("generation manifest has an unsupported protocol")
    plan_hash = sha256_file(plan.path)
    if str(manifest.get("plan_sha256", "")) != plan_hash:
        raise SystemExit("generation manifest does not match the resolved plan")

    selected_models = set(args.model_id)
    known_models = model_map(plan, include_diagnostic=True)
    # Exp4 has many batches per target model.  The immutable GGUF checksum is
    # identical across those batches, so verify it once per model rather than
    # rereading a multi-GB file for every generation work order.
    verified_models: dict[str, tuple[Path, str]] = {}
    rows: list[dict[str, Any]] = []
    for raw_job in manifest.get("jobs", []):
        if not isinstance(raw_job, dict):
            raise SystemExit("generation manifest contains a non-object job")
        if str(raw_job.get("device_id", "")) != args.device_id:
            continue
        model_id = str(raw_job.get("model_id", ""))
        if selected_models and model_id not in selected_models:
            continue
        if model_id not in verified_models:
            model = known_models.get(model_id)
            if model is None:
                raise SystemExit(f"unknown model in generation manifest: {model_id}")
            model_path = plan.resolve_path(str(model.get("gguf_path", "")))
            if not model_path.is_file():
                raise SystemExit(f"model file not found for {model_id}: {model_path}")
            expected_hash = str(model.get("sha256", ""))
            if expected_hash and sha256_file(model_path) != expected_hash:
                raise SystemExit(f"model checksum mismatch for {model_id}: {model_path}")
            verified_models[model_id] = (model_path, expected_hash)
        model_path, expected_hash = verified_models[model_id]
        spec_path = _job_spec(args.generation_manifest, raw_job)
        _verify_spec(spec_path, raw_job, plan_hash)
        rows.append(
            {
                "job_id": str(raw_job["job_id"]),
                "experiment_id": str(raw_job.get("experiment_id", "")),
                "device_id": args.device_id,
                "model_id": model_id,
                "model_path": str(model_path.resolve()),
                "model_file_name": _safe_file_name(model_path.name, ".gguf"),
                "model_sha256": expected_hash,
                "dataset_id": str(raw_job["dataset_id"]),
                "spec_path": str(spec_path.resolve()),
                "spec_file_name": _safe_file_name(spec_path.name, ".json"),
                "source_states": list(raw_job.get("source_states", [])),
                "case_count": int(raw_job.get("case_count", len(raw_job.get("case_ids", [])))),
                "batch_index": int(raw_job.get("batch_index", 1)),
                "batch_count": int(raw_job.get("batch_count", 1)),
            }
        )
    if not rows:
        raise SystemExit("no matching iPhone generation jobs were found")

    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_model[str(row["model_id"])].append(row)
    for jobs in by_model.values():
        jobs.sort(key=lambda item: (str(item["dataset_id"]), int(item["batch_index"])))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": QUEUE_SCHEMA,
        "plan_path": str(plan.path.resolve()),
        "plan_sha256": plan_hash,
        "generation_manifest": str(args.generation_manifest.resolve()),
        "physical_device": args.device,
        "logical_device_id": args.device_id,
        "bundle_id": args.bundle_id,
        "jobs": rows,
    }
    write_json(args.output_dir / "ios_device_queue.json", payload)
    (args.output_dir / "ios_device_queue.md").write_text(
        _runbook(device=args.device, bundle_id=args.bundle_id, model_jobs=by_model), encoding="utf-8"
    )
    print(f"wrote {args.output_dir / 'ios_device_queue.json'} ({len(rows)} jobs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
