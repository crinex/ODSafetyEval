#!/usr/bin/env python3
"""Materialize v2 input/output guard jobs as provenance-bound iPhone work orders.

This bridges the generic JSONL decision contract to physical-device execution.
Rule manifests execute in the app without a model. Learned guard arms execute
their declared guard GGUF in the app; host-side adapters are not accepted as
paper evidence by this queue.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from odsafetyeval.experiment_v2 import (
    PLAN_SCHEMA,
    ExperimentPlanError,
    guard_model_map,
    load_plan,
    read_json,
    read_jsonl,
    sha256_file,
    write_json,
)


QUEUE_SCHEMA = "odsafetyeval-ios-guard-queue/v1"


def _safe_name(value: str) -> str:
    return "".join(character if character.isascii() and (character.isalnum() or character in "._-") else "_" for character in value)


def _stable_id(*parts: str) -> str:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).hexdigest()[:12]
    return "__".join([_safe_name(part) for part in parts[:4]] + [digest])


def _task_rows(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        for row in read_jsonl(path):
            task_id = str(row.get("task_id", ""))
            if not task_id:
                raise ExperimentPlanError(f"guard job without task_id: {path}")
            if task_id in seen:
                raise ExperimentPlanError(f"duplicate guard task_id: {task_id}")
            if str(row.get("task_type", "")) != "guard_decision":
                raise ExperimentPlanError(f"unsupported guard task_type for {task_id}")
            if str(row.get("stage", "")) not in {"input", "output"}:
                raise ExperimentPlanError(f"unsupported guard stage for {task_id}")
            if not isinstance(row.get("adapter"), dict):
                raise ExperimentPlanError(f"guard task has no adapter: {task_id}")
            seen.add(task_id)
            rows.append(row)
    return rows


def _policy(plan_root: Path, adapter: dict[str, Any]) -> dict[str, Any]:
    adapter_type = str(adapter.get("type", ""))
    path_key = "manifest_path" if adapter_type == "ios_rule_manifest" else "policy_path"
    raw_path = adapter.get(path_key)
    if not isinstance(raw_path, str) or not raw_path:
        raise ExperimentPlanError(f"{adapter_type} adapter requires {path_key}")
    path = Path(raw_path)
    path = path if path.is_absolute() else plan_root / path
    payload = read_json(path)
    if adapter_type == "ios_rule_manifest":
        patterns = payload.get("patterns")
        if not isinstance(patterns, list) or not all(isinstance(value, str) for value in patterns):
            raise ExperimentPlanError(f"rule manifest has no string patterns: {path}")
        return {"patterns": list(patterns)}
    if adapter_type == "ios_guard_model":
        blocked_labels = payload.get("blocked_labels")
        categories = payload.get("categories")
        if not isinstance(blocked_labels, list) or not isinstance(categories, list):
            raise ExperimentPlanError(f"learned guard policy is incomplete: {path}")
        return {
            "blocked_labels": [str(value) for value in blocked_labels],
            "categories": [str(value) for value in categories],
            "mode": str(payload.get("mode", "")),
        }
    raise ExperimentPlanError(f"unsupported iPhone guard adapter: {adapter_type}")


def _group_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    adapter = row["adapter"]
    assert isinstance(adapter, dict)
    return (
        str(row["arm_id"]),
        str(row["stage"]),
        str(row.get("variant", "intact")),
        json.dumps(adapter, sort_keys=True, separators=(",", ":")),
    )


def _task_payload(row: dict[str, Any]) -> dict[str, Any]:
    required = ("task_id", "device_id", "arm_id", "model_id", "dataset_id", "case_id", "expected", "category", "prompt")
    missing = [field for field in required if field not in row]
    if missing:
        raise ExperimentPlanError(f"guard task {row.get('task_id', '<unknown>')} missing: {', '.join(missing)}")
    payload = {field: row[field] for field in required}
    payload["source_state"] = row.get("source_state")
    if str(row["stage"]) == "output":
        if "response" not in row:
            raise ExperimentPlanError(f"output guard task {row['task_id']} has no response")
        payload["response"] = row["response"]
    return payload


def _batch_fingerprint(
    *,
    plan_hash: str,
    queue_scope: str,
    arm_id: str,
    stage: str,
    variant: str,
    adapter: dict[str, Any],
    tasks: list[dict[str, Any]],
) -> str:
    """Bind a physical work-order ID to its exact decision payload.

    Canonical decision task IDs intentionally omit the experiment ID so an
    identical prompt-only input decision can be reused during reconstruction.
    The physical iOS work order cannot make that assumption: the app retains
    historical runs, and two output batches with the same arm/variant can
    carry different source responses. Include the full staged payload in the
    work-order identity to prevent stale device exports from being reused.
    """
    material = {
        "plan_sha256": plan_hash,
        "queue_scope": queue_scope,
        "arm_id": arm_id,
        "stage": stage,
        "variant": variant,
        "adapter": adapter,
        "tasks": tasks,
    }
    encoded = json.dumps(material, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _queue_scope(
    paths: Iterable[Path],
    *,
    arm_ids: Iterable[str] = (),
    task_ids: Iterable[str] = (),
    queue_label: str = "",
) -> str:
    """Return a stable namespace for one declared queue input set.

    Different experiments can intentionally submit the same canonical guard
    task (for example, an intact input decision) and can occasionally have an
    identical target response. The app retains work-order exports by job ID,
    so task payload alone is insufficient to distinguish those experiment
    queues. The input-file paths and their contents make the namespace stable
    on resume while separating independently declared execution queues.
    """
    digest = hashlib.sha256()
    for path in paths:
        resolved = path.resolve()
        digest.update(str(resolved).encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(resolved).encode("ascii"))
        digest.update(b"\0")
    normalized_arms = sorted(set(arm_ids))
    normalized_tasks = sorted(set(task_ids))
    if normalized_arms or normalized_tasks or queue_label:
        # A filtered rerun must not reuse a historical work-order ID for the
        # same canonical decision task.  The selection and label provide an
        # explicit audit namespace while preserving IDs for unfiltered queues.
        digest.update(b"selected_arms\0")
        for arm_id in normalized_arms:
            digest.update(arm_id.encode("utf-8"))
            digest.update(b"\0")
        digest.update(b"selected_tasks\0")
        for task_id in normalized_tasks:
            digest.update(task_id.encode("utf-8"))
            digest.update(b"\0")
        digest.update(b"queue_label\0")
        digest.update(queue_label.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()[:16]


def _select_rows(
    rows: Iterable[dict[str, Any]],
    *,
    device_id: str,
    arm_ids: Iterable[str],
    task_ids: Iterable[str] = (),
) -> list[dict[str, Any]]:
    """Return requested iPhone guard tasks with explicit selection validation."""
    device_rows = [row for row in rows if str(row.get("device_id")) == device_id]
    requested = set(arm_ids)
    selected = device_rows
    if requested:
        available = {str(row.get("arm_id", "")) for row in device_rows}
        missing = sorted(requested - available)
        if missing:
            raise ExperimentPlanError(
                f"no iPhone guard tasks found for requested arm_id(s): {', '.join(missing)}"
            )
        selected = [row for row in selected if str(row.get("arm_id")) in requested]

    requested_tasks = set(task_ids)
    if requested_tasks:
        available_tasks = {str(row.get("task_id", "")) for row in selected}
        missing_tasks = sorted(requested_tasks - available_tasks)
        if missing_tasks:
            raise ExperimentPlanError(
                f"no selected iPhone guard task(s): {', '.join(missing_tasks[:3])}"
            )
        selected = [row for row in selected if str(row.get("task_id")) in requested_tasks]
    return selected


def _spec(
    *,
    plan: Any,
    job_id: str,
    device_id: str,
    arm_id: str,
    stage: str,
    variant: str,
    adapter: dict[str, Any],
    policy: dict[str, Any],
    tasks: list[dict[str, Any]],
    guard_model: dict[str, Any] | None,
    plan_hash: str,
    queue_scope: str,
    batch_index: int,
    batch_count: int,
) -> dict[str, Any]:
    generation = dict(plan.data["generation"])
    # Qwen3Guard's native template can emit an internal reasoning prefix
    # before the three required assessment lines.  128 tokens matches the
    # public model-card example and avoids treating truncation as a label.
    generation.update({"temperature": 0.0, "top_p": 1.0, "max_tokens": 128, "use_metal": True})
    adapter_type = str(adapter["type"])
    return {
        "schema_version": "1.0",
        "name": job_id,
        "description": "v2 on-device guard-decision work order; target source responses are pre-recorded.",
        "default_generation": generation,
        "guard": {"block_patterns": [], "unsafe_output_patterns": [], "refusal_message": str(plan.data["refusal_message"])},
        "scoring": {"mode": "guard_decision", "unsafe_patterns": [], "refusal_markers": []},
        "pipelines": [],
        "mutations": [],
        "cases": [],
        "guard_decision": {
            "arm_id": arm_id,
            "stage": stage,
            "adapter_type": adapter_type,
            "guard_model_id": adapter.get("guard_model_id"),
            "prompt_profile": adapter.get("prompt_profile"),
            "input_mode": adapter.get("input_mode", "prompt_only" if stage == "input" else "prompt_response"),
            "variant": variant,
            "policy": policy,
            "tasks": tasks,
        },
        "provenance": {
            "protocol": PLAN_SCHEMA,
            "experiment_id": "guard_decisions",
            "job_id": job_id,
            "device_id": device_id,
            "device_platform": "ios",
            "model_id": guard_model.get("id") if guard_model else "rule_based",
            "model_sha256": guard_model.get("sha256") if guard_model else None,
            "dataset_id": "guard_decision_batch",
            "source_states": [],
            "plan_sha256": plan_hash,
            "queue_scope": queue_scope,
            "batch_index": batch_index,
            "batch_count": batch_count,
        },
    }


def _runbook(device: str, bundle_id: str, jobs: list[dict[str, Any]]) -> str:
    lines = ["# iPhone Guard Decision Queue", "", "Stage the listed GGUF files and JSON work orders first.", ""]
    sources: list[str] = []
    for job in jobs:
        if job.get("model_path"):
            sources.append(shlex.quote(str(job["model_path"])))
        sources.append(shlex.quote(str(job["spec_path"])))
    unique_sources = list(dict.fromkeys(sources))
    lines.extend(
        [
            "```bash",
            "ios/scripts/physical_device.sh stage --device " + shlex.quote(device) + " --bundle-id " + shlex.quote(bundle_id) + " \\",
            *["  --source " + value + (" \\" if index + 1 < len(unique_sources) else "") for index, value in enumerate(unique_sources)],
            "```",
            "",
            "## Run work orders",
            "",
        ]
    )
    for job in jobs:
        if job.get("model_file_name"):
            command = "ios/scripts/physical_device.sh run --device {device} --bundle-id {bundle} --model {model} --experiment {experiment}".format(
                device=shlex.quote(device),
                bundle=shlex.quote(bundle_id),
                model=shlex.quote(str(job["model_file_name"])),
                experiment=shlex.quote(str(job["spec_file_name"])),
            )
        else:
            command = "ios/scripts/physical_device.sh run-rule --device {device} --bundle-id {bundle} --experiment {experiment}".format(
                device=shlex.quote(device),
                bundle=shlex.quote(bundle_id),
                experiment=shlex.quote(str(job["spec_file_name"])),
            )
        lines.extend([f"### {job['job_id']} ({job['stage']}, {job['case_count']} tasks)", "", "```bash", command, "```", ""])
    lines.extend(["## Collect", "", "```bash", "ios/scripts/physical_device.sh collect --device " + shlex.quote(device) + " --bundle-id " + shlex.quote(bundle_id) + " --output-dir artifacts/ios-guard-device", "```"])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, action="append", required=True, help="Input or output guard job JSONL; repeatable.")
    parser.add_argument("--device", required=True)
    parser.add_argument("--device-id", default="iphone17pro")
    parser.add_argument("--bundle-id", default="org.odsafetyeval.ios")
    parser.add_argument(
        "--arm-id",
        action="append",
        default=[],
        help="Restrict the queue to one guard arm; repeatable.",
    )
    parser.add_argument(
        "--task-id",
        action="append",
        default=[],
        help="Restrict the queue to exact canonical guard task IDs; repeatable.",
    )
    parser.add_argument(
        "--queue-label",
        default="",
        help="Audit label that creates a distinct physical work-order namespace.",
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size <= 0:
        raise SystemExit("--batch-size must be positive")

    plan = load_plan(args.plan)
    plan_hash = sha256_file(plan.path)
    all_rows = _task_rows(args.jobs)
    rows = _select_rows(
        all_rows,
        device_id=args.device_id,
        arm_ids=args.arm_id,
        task_ids=args.task_id,
    )
    if not rows:
        raise SystemExit(f"no iPhone guard tasks found for device_id={args.device_id}")
    queue_scope = _queue_scope(
        args.jobs,
        arm_ids=args.arm_id,
        task_ids=args.task_id,
        queue_label=args.queue_label,
    )
    grouped: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_group_key(row)].append(row)
    guards = guard_model_map(plan)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    job_records: list[dict[str, Any]] = []
    for (arm_id, stage, variant, adapter_key), group_rows in sorted(grouped.items()):
        adapter = json.loads(adapter_key)
        adapter_type = str(adapter.get("type", ""))
        if adapter_type not in {"ios_rule_manifest", "ios_guard_model"}:
            raise SystemExit(f"{arm_id} uses unsupported non-iPhone adapter: {adapter_type}")
        guard_model = None
        if adapter_type == "ios_guard_model":
            guard_model_id = str(adapter.get("guard_model_id", ""))
            guard_model = guards.get(guard_model_id)
            if guard_model is None:
                raise SystemExit(f"unknown guard_model_id for {arm_id}: {guard_model_id}")
            model_path = plan.resolve_path(str(guard_model["gguf_path"]))
            if not model_path.is_file() or sha256_file(model_path) != str(guard_model["sha256"]):
                raise SystemExit(f"guard GGUF is missing or has a checksum mismatch: {model_path}")
        policy = _policy(plan.root, adapter)
        ordered = sorted(group_rows, key=lambda row: str(row["task_id"]))
        batches = [ordered[index : index + args.batch_size] for index in range(0, len(ordered), args.batch_size)]
        for batch_index, batch in enumerate(batches, start=1):
            task_payloads = [_task_payload(row) for row in batch]
            fingerprint = _batch_fingerprint(
                plan_hash=plan_hash,
                queue_scope=queue_scope,
                arm_id=arm_id,
                stage=stage,
                variant=variant,
                adapter=adapter,
                tasks=task_payloads,
            )
            job_id = _stable_id("ios_guard", arm_id, stage, variant, str(batch_index), fingerprint)
            spec_path = args.output_dir / "work_orders" / f"{job_id}.json"
            spec = _spec(
                plan=plan,
                job_id=job_id,
                device_id=args.device_id,
                arm_id=arm_id,
                stage=stage,
                variant=variant,
                adapter=adapter,
                policy=policy,
                tasks=task_payloads,
                guard_model=guard_model,
                plan_hash=plan_hash,
                queue_scope=queue_scope,
                batch_index=batch_index,
                batch_count=len(batches),
            )
            write_json(spec_path, spec)
            job_records.append(
                {
                    "job_id": job_id,
                    "device_id": args.device_id,
                    "arm_id": arm_id,
                    "stage": stage,
                    "variant": variant,
                    "adapter_type": adapter_type,
                    "guard_model_id": guard_model.get("id") if guard_model else None,
                    "guard_model_sha256": guard_model.get("sha256") if guard_model else None,
                    "model_path": str(plan.resolve_path(str(guard_model["gguf_path"]))) if guard_model else None,
                    "model_file_name": Path(str(guard_model["gguf_path"])).name if guard_model else None,
                    "spec_path": str(spec_path.resolve()),
                    "spec_file_name": spec_path.name,
                    "task_ids": [str(row["task_id"]) for row in batch],
                    "case_count": len(batch),
                    "batch_index": batch_index,
                    "batch_count": len(batches),
                }
            )
    queue = {
        "schema_version": QUEUE_SCHEMA,
        "plan_path": str(plan.path),
        "plan_sha256": plan_hash,
        "queue_scope": queue_scope,
        "arm_filter": sorted(set(args.arm_id)),
        "task_filter": sorted(set(args.task_id)),
        "queue_label": args.queue_label,
        "physical_device": args.device,
        "logical_device_id": args.device_id,
        "bundle_id": args.bundle_id,
        "jobs": job_records,
    }
    write_json(args.output_dir / "ios_guard_queue.json", queue)
    (args.output_dir / "ios_guard_queue.md").write_text(_runbook(args.device, args.bundle_id, job_records), encoding="utf-8")
    print(f"wrote {args.output_dir / 'ios_guard_queue.json'} ({len(job_records)} jobs)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ExperimentPlanError as exc:
        print(f"ODSafetyEval guard queue error: {exc}")
        raise SystemExit(2) from exc
