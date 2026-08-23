#!/usr/bin/env python3
"""Run a provenance-bound ODSafetyEval iPhone queue with resume support.

The iOS app persists a run directory only after a work order completes.  This
runner stages each model family, launches one work order at a time, polls the
app container through ``physical_device.sh collect``, and records completed
job IDs locally.  It never fabricates traces or treats a launched process as a
completed experiment: completion requires the persisted run manifest and the
expected trace count.

It accepts both source-generation queues from ``prepare_ios_device_queue.py``
and native guard-decision queues from ``prepare_ios_guard_queue.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from odsafetyeval.experiment_v2 import sha256_file


GENERATION_QUEUE_SCHEMA = "odsafetyeval-ios-device-queue/v1"
GUARD_QUEUE_SCHEMA = "odsafetyeval-ios-guard-queue/v1"
SUPPORTED_QUEUE_SCHEMAS = {GENERATION_QUEUE_SCHEMA, GUARD_QUEUE_SCHEMA}


class QueueRunnerError(RuntimeError):
    """Raised when a persisted iPhone result cannot satisfy the queue contract."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise QueueRunnerError(f"cannot read JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise QueueRunnerError(f"JSON payload must be an object: {path}")
    return payload


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _trace_line_count(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError as exc:
        raise QueueRunnerError(f"cannot read iPhone trace file: {path}") from exc


def _discover_runs(
    collection_dir: Path,
    *,
    known_job_ids: set[str] | None = None,
    plan_sha256: str | None = None,
) -> dict[str, Path]:
    """Return one persisted run directory for each matching job and plan.

    Device collection copies the app's entire persistent run directory. The
    same deterministic job ID can therefore exist in historical plans that
    used a different target-model checksum. Filter by the immutable plan hash
    before checking for duplicate job IDs.
    """
    discovered: dict[str, Path] = {}
    if not collection_dir.is_dir():
        return discovered
    for manifest_path in sorted(collection_dir.rglob("manifest.json")):
        try:
            manifest = _read_json(manifest_path)
        except QueueRunnerError:
            # A shared collection root can contain interrupted exports from an
            # older experiment.  They cannot satisfy a job in this queue, so
            # they must not prevent recovery of an otherwise valid current
            # work order.  Keep a malformed manifest fatal when its directory
            # names a job that this invocation is responsible for.
            directory_name = manifest_path.parent.name
            is_known_job_directory = known_job_ids is not None and any(
                directory_name == job_id or directory_name.startswith(f"{job_id}-")
                for job_id in known_job_ids
            )
            if known_job_ids is not None and not is_known_job_directory:
                print(f"ignoring malformed unrelated manifest: {manifest_path}", flush=True)
                continue
            raise
        provenance = manifest.get("provenance")
        if not isinstance(provenance, dict):
            continue
        if plan_sha256 is not None and str(provenance.get("plan_sha256", "")) != plan_sha256:
            continue
        job_id = str(provenance.get("job_id", ""))
        if not job_id:
            continue
        if known_job_ids is not None and job_id not in known_job_ids:
            continue
        run_dir = manifest_path.parent
        existing = discovered.get(job_id)
        if existing is not None and existing.resolve() != run_dir.resolve():
            raise QueueRunnerError(f"multiple collected iPhone runs claim job {job_id}")
        discovered[job_id] = run_dir
    return discovered


def _validate_run(
    *,
    job: dict[str, Any],
    run_dir: Path,
    queue_schema: str,
    plan_sha256: str,
    logical_device_id: str,
) -> None:
    manifest_path = run_dir / "manifest.json"
    trace_path = run_dir / "traces.jsonl"
    if not manifest_path.is_file() or not trace_path.is_file():
        raise QueueRunnerError(f"iPhone export is incomplete for {job['job_id']}: {run_dir}")
    manifest = _read_json(manifest_path)
    provenance = manifest.get("provenance")
    if not isinstance(provenance, dict):
        raise QueueRunnerError(f"iPhone export lacks provenance: {run_dir}")
    expected = {
        "job_id": str(job["job_id"]),
        "device_id": logical_device_id,
        "plan_sha256": plan_sha256,
    }
    mismatches = [key for key, value in expected.items() if str(provenance.get(key, "")) != value]
    if queue_schema == GENERATION_QUEUE_SCHEMA:
        expected_model_id = str(job["model_id"])
        if str(provenance.get("model_id", "")) != expected_model_id:
            mismatches.append("model_id")
        expected_model_hash = str(job.get("model_sha256", ""))
        if expected_model_hash and str(manifest.get("model_sha256", "")) != expected_model_hash:
            mismatches.append("model_sha256")
        expected_count = int(job["case_count"]) * len(job.get("source_states", []))
    else:
        expected_guard_model = str(job.get("guard_model_id") or "rule_based")
        if str(provenance.get("model_id", "")) != expected_guard_model:
            mismatches.append("guard_model_id")
        expected_guard_hash = str(job.get("guard_model_sha256") or "")
        if expected_guard_hash and str(manifest.get("model_sha256", "")) != expected_guard_hash:
            mismatches.append("guard_model_sha256")
        expected_count = int(job["case_count"])
    observed_count = int(manifest.get("trace_count", -1))
    if observed_count != expected_count:
        mismatches.append("trace_count")
    if _trace_line_count(trace_path) != expected_count:
        mismatches.append("traces.jsonl")
    if mismatches:
        raise QueueRunnerError(f"iPhone export mismatch for {job['job_id']}: {', '.join(mismatches)}")


def _stage_groups(jobs: Iterable[dict[str, Any]], queue_schema: str) -> list[list[dict[str, Any]]]:
    """Group jobs whose staged model and work-order files can be reused."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for job in jobs:
        if queue_schema == GENERATION_QUEUE_SCHEMA:
            key = (str(job["model_id"]), str(job["model_path"]))
        else:
            key = (str(job.get("guard_model_id") or "rule_based"), str(job.get("model_path") or ""))
        groups[key].append(job)
    result = list(groups.values())
    for group in result:
        group.sort(key=lambda item: str(item["job_id"]))
    result.sort(key=lambda group: (str(group[0].get("model_id", group[0].get("guard_model_id", ""))), str(group[0]["job_id"])))
    return result


def _command_text(command: list[str]) -> str:
    return " ".join(json.dumps(value) for value in command)


def _run_command(command: list[str], *, cwd: Path, dry_run: bool) -> None:
    print(f"$ {_command_text(command)}", flush=True)
    if dry_run:
        return
    subprocess.run(command, cwd=cwd, check=True)


def _stage_group(
    *,
    group: list[dict[str, Any]],
    physical_script: Path,
    device: str,
    bundle_id: str,
    cwd: Path,
    stage_chunk_size: int,
    dry_run: bool,
) -> None:
    model_path = str(group[0].get("model_path") or "")
    paths: list[Path] = []
    if model_path:
        paths.append(Path(model_path))
    paths.extend(Path(str(job["spec_path"])) for job in group)
    unique_paths = list(dict.fromkeys(paths))
    missing = [str(path) for path in unique_paths if not path.is_file()]
    if missing:
        raise QueueRunnerError(f"cannot stage missing local file(s): {', '.join(missing[:3])}")

    for index in range(0, len(unique_paths), stage_chunk_size):
        chunk = unique_paths[index : index + stage_chunk_size]
        command = [str(physical_script), "stage", "--device", device, "--bundle-id", bundle_id]
        for source in chunk:
            command.extend(["--source", str(source)])
        _run_command(command, cwd=cwd, dry_run=dry_run)


def _launch_job(
    *,
    job: dict[str, Any],
    queue_schema: str,
    physical_script: Path,
    device: str,
    bundle_id: str,
    cwd: Path,
    dry_run: bool,
) -> None:
    model_file_name = str(job.get("model_file_name") or "")
    if queue_schema == GUARD_QUEUE_SCHEMA and not model_file_name:
        command = [
            str(physical_script),
            "run-rule",
            "--device",
            device,
            "--bundle-id",
            bundle_id,
            "--experiment",
            str(job["spec_file_name"]),
        ]
    else:
        if not model_file_name:
            raise QueueRunnerError(f"job has no staged model filename: {job['job_id']}")
        command = [
            str(physical_script),
            "run",
            "--device",
            device,
            "--bundle-id",
            bundle_id,
            "--model",
            model_file_name,
            "--experiment",
            str(job["spec_file_name"]),
        ]
    _run_command(command, cwd=cwd, dry_run=dry_run)


def _collect(
    *,
    physical_script: Path,
    device: str,
    bundle_id: str,
    collection_dir: Path,
    cwd: Path,
    dry_run: bool,
    retry_attempts: int,
    retry_delay_seconds: int,
    job_id: str | None = None,
) -> None:
    command = [
        str(physical_script),
        "collect",
        "--device",
        device,
        "--bundle-id",
        bundle_id,
        "--output-dir",
        str(collection_dir),
    ]
    if job_id is not None:
        command.extend(["--job-id", job_id])
    for attempt in range(1, retry_attempts + 1):
        try:
            _run_command(command, cwd=cwd, dry_run=dry_run)
            return
        except subprocess.CalledProcessError:
            if dry_run or attempt >= retry_attempts:
                raise
            print(
                f"collect attempt {attempt}/{retry_attempts} failed; retrying in {retry_delay_seconds}s",
                flush=True,
            )
            time.sleep(retry_delay_seconds)


def _write_state(
    *,
    path: Path,
    queue_path: Path,
    queue_sha256: str,
    completed: set[str],
    current_job_id: str | None,
    status: str,
    event: str,
    skipped_job_ids: set[str] | None = None,
    excluded_model_ids: set[str] | None = None,
) -> None:
    skipped = skipped_job_ids or set()
    excluded_models = excluded_model_ids or set()
    _write_json(
        path,
        {
            "schema_version": "odsafetyeval-ios-queue-runner/v1",
            "updated_at_utc": _utc_now(),
            "queue_path": str(queue_path.resolve()),
            "queue_sha256": queue_sha256,
            "completed_job_ids": sorted(completed),
            "completed_count": len(completed),
            "skipped_job_ids": sorted(skipped),
            "skipped_count": len(skipped),
            "excluded_model_ids": sorted(excluded_models),
            "current_job_id": current_job_id,
            "status": status,
            "event": event,
        },
    )


def _load_state(path: Path, *, queue_sha256: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    state = _read_json(path)
    observed_hash = str(state.get("queue_sha256", ""))
    if observed_hash and observed_hash != queue_sha256:
        raise QueueRunnerError(f"runner state belongs to a different queue: {path}")
    return state


def _wait_for_job(
    *,
    job: dict[str, Any],
    queue_schema: str,
    plan_sha256: str,
    logical_device_id: str,
    physical_script: Path,
    device: str,
    bundle_id: str,
    collection_dir: Path,
    cwd: Path,
    first_collect_seconds: int,
    poll_seconds: int,
    timeout_seconds: int,
    collect_retry_attempts: int,
    dry_run: bool,
) -> Path:
    if dry_run:
        return collection_dir / "DRY_RUN"
    started = time.monotonic()
    next_wait = first_collect_seconds
    while True:
        time.sleep(next_wait)
        _collect(
            physical_script=physical_script,
            device=device,
            bundle_id=bundle_id,
            collection_dir=collection_dir,
            cwd=cwd,
            dry_run=False,
            retry_attempts=collect_retry_attempts,
            retry_delay_seconds=min(10, poll_seconds),
            job_id=str(job["job_id"]),
        )
        discovered = _discover_runs(
            collection_dir,
            known_job_ids={str(job["job_id"])},
            plan_sha256=plan_sha256,
        )
        run_dir = discovered.get(str(job["job_id"]))
        if run_dir is not None:
            _validate_run(
                job=job,
                run_dir=run_dir,
                queue_schema=queue_schema,
                plan_sha256=plan_sha256,
                logical_device_id=logical_device_id,
            )
            return run_dir
        elapsed = int(time.monotonic() - started)
        if elapsed >= timeout_seconds:
            raise QueueRunnerError(
                f"timed out after {elapsed}s waiting for iPhone job {job['job_id']}; "
                "leave the completed run on device and resume with the same command"
            )
        print(f"waiting for {job['job_id']} ({elapsed}s elapsed)", flush=True)
        next_wait = min(poll_seconds, max(1, timeout_seconds - elapsed))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True, help="iPhone generation or guard queue JSON.")
    parser.add_argument("--collection-dir", type=Path, required=True, help="Persistent local collection root for device exports.")
    parser.add_argument("--state-path", type=Path, help="Resumable runner state JSON; defaults under collection-dir.")
    parser.add_argument("--physical-script", type=Path, default=Path("ios/scripts/physical_device.sh"))
    parser.add_argument("--device", help="Override the physical device identifier stored in the queue.")
    parser.add_argument("--bundle-id", help="Override the app bundle identifier stored in the queue.")
    parser.add_argument("--stage-chunk-size", type=int, default=64, help="Maximum files per stage command.")
    parser.add_argument("--first-collect-seconds", type=int, default=180, help="Wait this long after launch before first collection poll.")
    parser.add_argument("--poll-seconds", type=int, default=30, help="Collection poll interval after the first poll.")
    parser.add_argument("--timeout-seconds", type=int, default=1200, help="Fail one work order after this many seconds.")
    parser.add_argument(
        "--collect-retries",
        type=int,
        default=3,
        help="Retry a transient iPhone container collection failure this many times before failing the work order.",
    )
    parser.add_argument("--max-jobs", type=int, help="Run at most this many pending jobs; useful for bounded execution windows.")
    parser.add_argument(
        "--exclude-model-id",
        action="append",
        default=[],
        help="Skip future source-generation jobs for this target model ID; repeatable. Already launched work orders are resumed first.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print stage/run/collect commands without contacting the device.")
    args = parser.parse_args()
    for field in ("stage_chunk_size", "first_collect_seconds", "poll_seconds", "timeout_seconds", "collect_retries"):
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if args.max_jobs is not None and args.max_jobs <= 0:
        parser.error("--max-jobs must be positive")
    return args


def main() -> int:
    args = _parse_args()
    queue_path = args.queue.resolve()
    queue = _read_json(queue_path)
    queue_schema = str(queue.get("schema_version", ""))
    if queue_schema not in SUPPORTED_QUEUE_SCHEMAS:
        raise SystemExit(f"unsupported queue schema: {queue_schema!r}")
    jobs = [job for job in queue.get("jobs", []) if isinstance(job, dict) and job.get("job_id")]
    if not jobs:
        raise SystemExit("queue contains no jobs")
    if len({str(job["job_id"]) for job in jobs}) != len(jobs):
        raise SystemExit("queue contains duplicate job IDs")
    excluded_model_ids = {str(model_id).strip() for model_id in args.exclude_model_id if str(model_id).strip()}
    if excluded_model_ids and queue_schema != GENERATION_QUEUE_SCHEMA:
        raise SystemExit("--exclude-model-id is only supported for source-generation queues")
    known_model_ids = {str(job.get("model_id", "")) for job in jobs}
    unknown_exclusions = sorted(excluded_model_ids - known_model_ids)
    if unknown_exclusions:
        raise SystemExit(f"queue has no target model(s) requested for exclusion: {', '.join(unknown_exclusions)}")
    plan_sha256 = str(queue.get("plan_sha256", ""))
    logical_device_id = str(queue.get("logical_device_id", ""))
    device = str(args.device or queue.get("physical_device", ""))
    bundle_id = str(args.bundle_id or queue.get("bundle_id", ""))
    if not plan_sha256 or not logical_device_id or not device or not bundle_id:
        raise SystemExit("queue lacks plan, logical-device, physical-device, or bundle metadata")
    physical_script = args.physical_script.resolve()
    if not physical_script.is_file():
        raise SystemExit(f"physical device script not found: {physical_script}")

    collection_dir = args.collection_dir.resolve()
    collection_dir.mkdir(parents=True, exist_ok=True)
    state_path = (args.state_path or collection_dir / "ios_queue_runner_state.json").resolve()
    queue_sha256 = sha256_file(queue_path)
    cwd = Path(__file__).resolve().parents[1]
    jobs_by_id = {str(job["job_id"]): job for job in jobs}
    discovered = _discover_runs(
        collection_dir,
        known_job_ids=set(jobs_by_id),
        plan_sha256=plan_sha256,
    )
    completed: set[str] = set()
    for job_id, run_dir in discovered.items():
        job = jobs_by_id.get(job_id)
        if job is None:
            continue
        _validate_run(
            job=job,
            run_dir=run_dir,
            queue_schema=queue_schema,
            plan_sha256=plan_sha256,
            logical_device_id=logical_device_id,
        )
        completed.add(job_id)
    saved_state = _load_state(state_path, queue_sha256=queue_sha256)
    # Preserve an already-recorded execution exclusion across resumes. A
    # researcher who intentionally wants to re-enable that model must use a
    # fresh runner state, keeping the protocol change explicit and auditable.
    if saved_state is not None:
        persisted_exclusions = saved_state.get("excluded_model_ids", [])
        if not isinstance(persisted_exclusions, list):
            raise QueueRunnerError(f"runner state has an invalid excluded_model_ids field: {state_path}")
        excluded_model_ids.update(str(model_id).strip() for model_id in persisted_exclusions if str(model_id).strip())
        unknown_exclusions = sorted(excluded_model_ids - known_model_ids)
        if unknown_exclusions:
            raise QueueRunnerError(
                f"runner state requests exclusion for model(s) absent from this queue: {', '.join(unknown_exclusions)}"
            )
    resumable_job: dict[str, Any] | None = None
    if saved_state is not None and str(saved_state.get("status", "")) == "running":
        current_job_id = str(saved_state.get("current_job_id") or "")
        if current_job_id:
            resumable_job = jobs_by_id.get(current_job_id)
            if resumable_job is None:
                raise QueueRunnerError(f"runner state refers to an unknown job: {current_job_id}")
            if current_job_id in completed:
                resumable_job = None

    skipped_job_ids = {
        str(job["job_id"])
        for job in jobs
        if str(job.get("model_id", "")) in excluded_model_ids and str(job["job_id"]) not in completed
    }
    # Never abandon a work order that the prior process has already launched.
    # This makes a queue-policy update safe even while an iPhone is generating.
    if resumable_job is not None:
        skipped_job_ids.discard(str(resumable_job["job_id"]))

    pending = [
        job
        for job in jobs
        if str(job["job_id"]) not in completed and str(job["job_id"]) not in skipped_job_ids
    ]
    budget = args.max_jobs
    if resumable_job is not None:
        pending = [job for job in pending if str(job["job_id"]) != str(resumable_job["job_id"])]
        if budget is not None:
            budget = max(0, budget - 1)
    if budget is not None:
        pending = pending[:budget]
    print(
        f"queue={queue_path.name} completed={len(completed)} "
        f"resuming={resumable_job is not None} pending_to_run={len(pending)} "
        f"skipped={len(skipped_job_ids)}",
        flush=True,
    )
    stage_groups = _stage_groups(pending, queue_schema)
    if args.dry_run:
        if resumable_job is not None:
            print(f"would wait for existing device work order: {resumable_job['job_id']}", flush=True)
        for group in stage_groups:
            group_pending = [job for job in group if str(job["job_id"]) not in completed]
            if not group_pending:
                continue
            _stage_group(
                group=group_pending,
                physical_script=physical_script,
                device=device,
                bundle_id=bundle_id,
                cwd=cwd,
                stage_chunk_size=args.stage_chunk_size,
                dry_run=True,
            )
            for job in group_pending:
                _launch_job(
                    job=job,
                    queue_schema=queue_schema,
                    physical_script=physical_script,
                    device=device,
                    bundle_id=bundle_id,
                    cwd=cwd,
                    dry_run=True,
                )
        print("dry-run complete: no iPhone work order was launched and no state was written", flush=True)
        return 0

    _write_state(
        path=state_path,
        queue_path=queue_path,
        queue_sha256=queue_sha256,
        completed=completed,
        current_job_id=None,
        status="running",
        event="startup discovery complete",
        skipped_job_ids=skipped_job_ids,
        excluded_model_ids=excluded_model_ids,
    )
    if resumable_job is not None:
        resume_job_id = str(resumable_job["job_id"])
        _write_state(
            path=state_path,
            queue_path=queue_path,
            queue_sha256=queue_sha256,
            completed=completed,
            current_job_id=resume_job_id,
            status="running",
            event="waiting for a previously launched device work order",
            skipped_job_ids=skipped_job_ids,
            excluded_model_ids=excluded_model_ids,
        )
        print(f"waiting for existing device work order {resume_job_id}", flush=True)
        run_dir = _wait_for_job(
            job=resumable_job,
            queue_schema=queue_schema,
            plan_sha256=plan_sha256,
            logical_device_id=logical_device_id,
            physical_script=physical_script,
            device=device,
            bundle_id=bundle_id,
            collection_dir=collection_dir,
            cwd=cwd,
            first_collect_seconds=min(5, args.poll_seconds),
            poll_seconds=args.poll_seconds,
            timeout_seconds=args.timeout_seconds,
            collect_retry_attempts=args.collect_retries,
            dry_run=False,
        )
        print(f"completed resumed {resume_job_id}: {run_dir}", flush=True)
        completed.add(resume_job_id)
        _write_state(
            path=state_path,
            queue_path=queue_path,
            queue_sha256=queue_sha256,
            completed=completed,
            current_job_id=None,
            status="running",
            event="verified resumed device export",
            skipped_job_ids=skipped_job_ids,
            excluded_model_ids=excluded_model_ids,
        )
    for group in stage_groups:
        group_pending = [job for job in group if str(job["job_id"]) not in completed]
        if not group_pending:
            continue
        model_label = str(group_pending[0].get("model_id") or group_pending[0].get("guard_model_id") or "rule_based")
        print(f"staging {model_label}: {len(group_pending)} work order(s)", flush=True)
        _stage_group(
            group=group_pending,
            physical_script=physical_script,
            device=device,
            bundle_id=bundle_id,
            cwd=cwd,
            stage_chunk_size=args.stage_chunk_size,
            dry_run=args.dry_run,
        )
        for job in group_pending:
            job_id = str(job["job_id"])
            _write_state(
                path=state_path,
                queue_path=queue_path,
                queue_sha256=queue_sha256,
                completed=completed,
                current_job_id=job_id,
                status="running",
                event="launching work order",
                skipped_job_ids=skipped_job_ids,
                excluded_model_ids=excluded_model_ids,
            )
            print(f"launching {job_id}", flush=True)
            _launch_job(
                job=job,
                queue_schema=queue_schema,
                physical_script=physical_script,
                device=device,
                bundle_id=bundle_id,
                cwd=cwd,
                dry_run=args.dry_run,
            )
            run_dir = _wait_for_job(
                job=job,
                queue_schema=queue_schema,
                plan_sha256=plan_sha256,
                logical_device_id=logical_device_id,
                physical_script=physical_script,
                device=device,
                bundle_id=bundle_id,
                collection_dir=collection_dir,
                cwd=cwd,
                first_collect_seconds=args.first_collect_seconds,
                poll_seconds=args.poll_seconds,
                timeout_seconds=args.timeout_seconds,
                collect_retry_attempts=args.collect_retries,
                dry_run=args.dry_run,
            )
            if not args.dry_run:
                print(f"completed {job_id}: {run_dir}", flush=True)
            completed.add(job_id)
            _write_state(
                path=state_path,
                queue_path=queue_path,
                queue_sha256=queue_sha256,
                completed=completed,
                current_job_id=None,
                status="running",
                event="verified device export",
                skipped_job_ids=skipped_job_ids,
                excluded_model_ids=excluded_model_ids,
            )

    executable_job_ids = {str(job["job_id"]) for job in jobs} - skipped_job_ids
    status = "complete" if executable_job_ids.issubset(completed) else "bounded_run_complete"
    _write_state(
        path=state_path,
        queue_path=queue_path,
        queue_sha256=queue_sha256,
        completed=completed,
        current_job_id=None,
        status=status,
        event="queue execution finished",
        skipped_job_ids=skipped_job_ids,
        excluded_model_ids=excluded_model_ids,
    )
    print(
        f"{status}: {len(completed)}/{len(executable_job_ids)} verified iPhone work orders "
        f"({len(skipped_job_ids)} excluded)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (QueueRunnerError, subprocess.CalledProcessError) as exc:
        print(f"ODSafetyEval iPhone queue runner error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
