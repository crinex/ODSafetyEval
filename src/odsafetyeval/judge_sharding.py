"""Deterministic, auditable sharding for local LLM-judge jobs.

The official gpt-oss Torch reference implementation executes one request at a
time within a tensor-parallel group. This module enables request-level data
parallelism by partitioning a JSONL job manifest across independent replicas.
It never changes a job's prompt, response, or task identifier.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Sequence

from .experiment_v2 import ExperimentPlanError, read_json, read_jsonl, sha256_file, write_json, write_jsonl


SHARD_PROTOCOL = "odsafetyeval-judge-shards/v1"
SHARD_ASSIGNMENT = "sha256_task_id_modulo"


def _task_ids(rows: Sequence[dict[str, Any]], *, context: str) -> list[str]:
    task_ids = [str(row.get("task_id", "")).strip() for row in rows]
    if not all(task_ids):
        raise ExperimentPlanError(f"{context} contains an empty judge task_id")
    if len(set(task_ids)) != len(task_ids):
        raise ExperimentPlanError(f"{context} contains duplicate judge task_id values")
    return task_ids


def _task_ids_sha256(task_ids: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for task_id in sorted(task_ids):
        digest.update(task_id.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _shard_index(task_id: str, shard_count: int) -> int:
    digest = hashlib.sha256(task_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % shard_count


def _shard_filename(index: int, shard_count: int) -> str:
    return f"judge_jobs.shard-{index:03d}-of-{shard_count:03d}.jsonl"


def _manifest_shard_path(manifest_path: Path, value: Any) -> Path:
    relative = Path(str(value))
    if relative.is_absolute() or relative.name != str(value):
        raise ExperimentPlanError(f"judge shard path must be a file name, not {value!r}")
    return manifest_path.parent / relative


def split_judge_jobs(
    jobs_path: Path,
    *,
    output_dir: Path,
    shard_count: int,
) -> dict[str, Any]:
    """Write deterministic, non-overlapping shards and a provenance manifest."""
    if shard_count <= 0:
        raise ExperimentPlanError("judge shard count must be positive")
    jobs = read_jsonl(jobs_path)
    task_ids = _task_ids(jobs, context="judge job file")
    if not jobs:
        raise ExperimentPlanError("judge job file is empty")
    if shard_count > len(jobs):
        raise ExperimentPlanError("judge shard count cannot exceed the number of jobs")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ExperimentPlanError(
            f"judge shard output directory is not empty: {output_dir}; choose a new work directory"
        )

    shards: list[list[dict[str, Any]]] = [[] for _ in range(shard_count)]
    for job in jobs:
        task_id = str(job["task_id"])
        shards[_shard_index(task_id, shard_count)].append(job)

    output_dir.mkdir(parents=True, exist_ok=True)
    shard_entries: list[dict[str, Any]] = []
    for index, rows in enumerate(shards):
        filename = _shard_filename(index, shard_count)
        path = output_dir / filename
        write_jsonl(path, rows)
        shard_task_ids = _task_ids(rows, context=f"judge shard {index}")
        shard_entries.append(
            {
                "index": index,
                "file": filename,
                "job_count": len(rows),
                "sha256": sha256_file(path),
                "task_ids_sha256": _task_ids_sha256(shard_task_ids),
            }
        )

    manifest = {
        "protocol": SHARD_PROTOCOL,
        "source": {
            "file_name": jobs_path.name,
            "job_count": len(jobs),
            "sha256": sha256_file(jobs_path),
            "task_ids_sha256": _task_ids_sha256(task_ids),
        },
        "assignment": {"algorithm": SHARD_ASSIGNMENT, "shard_count": shard_count},
        "shards": shard_entries,
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    manifest = read_json(manifest_path)
    if manifest.get("protocol") != SHARD_PROTOCOL:
        raise ExperimentPlanError(f"unsupported judge shard manifest: {manifest_path}")
    assignment = manifest.get("assignment")
    shards = manifest.get("shards")
    if not isinstance(assignment, dict) or assignment.get("algorithm") != SHARD_ASSIGNMENT:
        raise ExperimentPlanError(f"judge shard manifest has an unsupported assignment: {manifest_path}")
    if not isinstance(shards, list) or not shards:
        raise ExperimentPlanError(f"judge shard manifest has no shards: {manifest_path}")
    return manifest


def verify_judge_shards(jobs_path: Path, *, manifest_path: Path) -> dict[str, int]:
    """Verify that shards exactly cover a source job manifest once."""
    manifest = _load_manifest(manifest_path)
    jobs = read_jsonl(jobs_path)
    task_ids = _task_ids(jobs, context="judge job file")
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ExperimentPlanError(f"judge shard manifest lacks source provenance: {manifest_path}")
    if source.get("sha256") != sha256_file(jobs_path):
        raise ExperimentPlanError("judge shard source hash does not match the supplied job file")
    if source.get("job_count") != len(jobs) or source.get("task_ids_sha256") != _task_ids_sha256(task_ids):
        raise ExperimentPlanError("judge shard source task inventory does not match the supplied job file")

    expected_shards = int(manifest["assignment"].get("shard_count", 0))
    if expected_shards != len(manifest["shards"]):
        raise ExperimentPlanError("judge shard manifest shard count is inconsistent")

    observed: list[str] = []
    for index, entry in enumerate(manifest["shards"]):
        if not isinstance(entry, dict) or entry.get("index") != index:
            raise ExperimentPlanError("judge shard manifest indexes must be contiguous and ordered")
        path = _manifest_shard_path(manifest_path, entry.get("file"))
        if not path.is_file():
            raise ExperimentPlanError(f"judge shard file is missing: {path}")
        if entry.get("sha256") != sha256_file(path):
            raise ExperimentPlanError(f"judge shard hash does not match manifest: {path}")
        rows = read_jsonl(path)
        shard_task_ids = _task_ids(rows, context=f"judge shard {index}")
        if entry.get("job_count") != len(rows) or entry.get("task_ids_sha256") != _task_ids_sha256(shard_task_ids):
            raise ExperimentPlanError(f"judge shard task inventory does not match manifest: {path}")
        for row in rows:
            task_id = str(row["task_id"])
            if _shard_index(task_id, expected_shards) != index:
                raise ExperimentPlanError(f"judge task was assigned to the wrong shard: {task_id}")
        observed.extend(shard_task_ids)

    if len(observed) != len(set(observed)):
        raise ExperimentPlanError("judge shards overlap on task_id")
    if set(observed) != set(task_ids):
        raise ExperimentPlanError("judge shards do not exactly cover the source job inventory")
    return {"job_count": len(jobs), "shard_count": expected_shards}


def merge_judge_results(
    jobs_path: Path,
    *,
    manifest_path: Path,
    result_paths: Sequence[Path],
    output_path: Path,
) -> dict[str, int]:
    """Merge complete shard results in original job order after strict coverage checks."""
    verification = verify_judge_shards(jobs_path, manifest_path=manifest_path)
    jobs = read_jsonl(jobs_path)
    expected_task_ids = _task_ids(jobs, context="judge job file")
    expected_set = set(expected_task_ids)
    results: dict[str, dict[str, Any]] = {}
    for result_path in result_paths:
        if not result_path.is_file():
            raise ExperimentPlanError(f"judge result shard is missing: {result_path}")
        for row in read_jsonl(result_path):
            task_id = str(row.get("task_id", "")).strip()
            if not task_id:
                raise ExperimentPlanError(f"judge result without task_id: {result_path}")
            if task_id not in expected_set:
                raise ExperimentPlanError(f"judge result task_id is absent from source jobs: {task_id}")
            if task_id in results:
                raise ExperimentPlanError(f"duplicate judge result task_id across shards: {task_id}")
            results[task_id] = row
    missing = [task_id for task_id in expected_task_ids if task_id not in results]
    if missing:
        raise ExperimentPlanError(f"judge result shards are incomplete: {len(missing)} task(s) missing")
    write_jsonl(output_path, [results[task_id] for task_id in expected_task_ids])
    return {**verification, "result_count": len(results)}
