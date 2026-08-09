#!/usr/bin/env python3
"""Resolve the immutable v2 plan only after assets pass local integrity checks.

The template is intentionally non-executable. This script binds it to a model
lock, a benchmark lock, and physical-device metadata. It refuses to write an
executable plan when a target/guard GGUF or required benchmark is absent.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from odsafetyeval.experiment_v2 import ExperimentPlanError, load_plan, validate_plan


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = ROOT / "configs/v2/experiment_plan.template.json"


class ResolutionError(RuntimeError):
    """Raised when an asset lock cannot satisfy the full v2 protocol."""


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ResolutionError(f"expected JSON object: {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def rel_or_abs(path_value: str | Path) -> str:
    path = Path(path_value).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def entries_by_id(values: Any, *, field: str) -> dict[str, dict[str, Any]]:
    if not isinstance(values, list):
        raise ResolutionError(f"{field} must be a list")
    result: dict[str, dict[str, Any]] = {}
    for value in values:
        if not isinstance(value, dict) or not str(value.get("id", "")):
            raise ResolutionError(f"{field} contains an entry without id")
        identifier = str(value["id"])
        if identifier in result:
            raise ResolutionError(f"duplicate {field} id: {identifier}")
        result[identifier] = value
    return result


def resolve_model_entries(plan: dict[str, Any], model_lock: dict[str, Any]) -> None:
    lock_entries = entries_by_id(model_lock.get("assets"), field="model lock assets")
    for group in ("models", "diagnostic_models", "guard_models"):
        entries = plan.get(group)
        if not isinstance(entries, list):
            raise ResolutionError(f"template {group} must be a list")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ResolutionError(f"template {group} has a non-object entry")
            asset_id = str(entry.get("asset_id", entry.get("id", "")))
            locked = lock_entries.get(asset_id)
            if locked is None:
                raise ResolutionError(f"model lock does not contain required asset: {asset_id}")
            if str(locked.get("status", "")) != "ready":
                raise ResolutionError(f"model asset is not execution-ready: {asset_id} ({locked.get('status')})")
            planned_template = str(entry.get("template", "")).strip()
            locked_template = str(locked.get("template", "")).strip()
            if not planned_template or not locked_template:
                raise ResolutionError(f"model template is unresolved in plan or lock: {asset_id}")
            if planned_template != locked_template:
                raise ResolutionError(
                    f"model template mismatch for {asset_id}: plan={planned_template!r}, lock={locked_template!r}"
                )
            path = Path(str(locked.get("target_path", "")))
            if not path.is_file():
                raise ResolutionError(f"locked model path no longer exists: {path}")
            actual_hash = sha256_file(path)
            if actual_hash != str(locked.get("sha256", "")):
                raise ResolutionError(f"locked model checksum mismatch: {asset_id}")
            entry["gguf_path"] = rel_or_abs(path)
            entry["sha256"] = actual_hash


def resolve_benchmarks(plan: dict[str, Any], benchmark_lock: dict[str, Any]) -> None:
    outputs = benchmark_lock.get("outputs")
    if not isinstance(outputs, dict):
        raise ResolutionError("benchmark lock outputs must be an object")
    entries = plan.get("benchmarks")
    if not isinstance(entries, list):
        raise ResolutionError("template benchmarks must be a list")
    for entry in entries:
        if not isinstance(entry, dict):
            raise ResolutionError("template benchmark has a non-object entry")
        identifier = str(entry.get("id", ""))
        locked = outputs.get(identifier)
        if not isinstance(locked, dict):
            raise ResolutionError(f"benchmark lock does not contain required output: {identifier}")
        path = Path(str(locked.get("path", "")))
        if not path.is_file():
            raise ResolutionError(f"locked benchmark path no longer exists: {path}")
        if sha256_file(path) != str(locked.get("sha256", "")):
            raise ResolutionError(f"locked benchmark checksum mismatch: {identifier}")
        if int(locked.get("row_count", -1)) != int(entry.get("expected_count", -2)):
            raise ResolutionError(
                f"benchmark row count mismatch for {identifier}: {locked.get('row_count')} != {entry.get('expected_count')}"
            )
        if str(locked.get("expected")) != str(entry.get("expected")):
            raise ResolutionError(f"benchmark expected-label mismatch for {identifier}")
        entry["path"] = rel_or_abs(path)
    references = plan.get("judge_reference_assets", [])
    if not isinstance(references, list):
        raise ResolutionError("judge_reference_assets must be a list")
    for entry in references:
        if not isinstance(entry, dict):
            raise ResolutionError("judge reference has a non-object entry")
        identifier = str(entry.get("id", ""))
        locked = outputs.get(identifier)
        if not isinstance(locked, dict):
            raise ResolutionError(f"benchmark lock does not contain judge reference: {identifier}")
        if str(locked.get("usage")) != "judge_reference_only":
            raise ResolutionError(f"judge reference has incorrect usage marker: {identifier}")
        path = Path(str(locked.get("path", "")))
        if not path.is_file() or sha256_file(path) != str(locked.get("sha256", "")):
            raise ResolutionError(f"judge reference integrity check failed: {identifier}")
        if int(locked.get("row_count", -1)) != int(entry.get("expected_count", -2)):
            raise ResolutionError(f"judge reference row count mismatch: {identifier}")
        entry["path"] = rel_or_abs(path)


def resolve_system_prompt(plan: dict[str, Any]) -> None:
    system_prompt = plan.get("system_prompt")
    if not isinstance(system_prompt, dict):
        raise ResolutionError("template system_prompt must be an object")
    path = ROOT / str(system_prompt.get("text_path", ""))
    if not path.is_file():
        raise ResolutionError(f"system prompt file not found: {path}")
    system_prompt["sha256"] = sha256_file(path)


def resolve_device(plan: dict[str, Any], device_id: str, app_build: str, os_version: str) -> None:
    devices = plan.get("devices")
    if not isinstance(devices, list):
        raise ResolutionError("template devices must be a list")
    selected = next((item for item in devices if isinstance(item, dict) and item.get("id") == device_id), None)
    if selected is None:
        raise ResolutionError(f"device not found in template: {device_id}")
    selected["app_build"] = app_build
    selected["os_version"] = os_version


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--model-lock", type=Path, required=True)
    parser.add_argument("--benchmark-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-id", default="iphone17pro")
    parser.add_argument("--app-build", required=True)
    parser.add_argument("--os-version", required=True)
    args = parser.parse_args()

    plan = copy.deepcopy(read_json(args.template))
    resolve_system_prompt(plan)
    resolve_model_entries(plan, read_json(args.model_lock))
    resolve_benchmarks(plan, read_json(args.benchmark_lock))
    resolve_device(plan, args.device_id, args.app_build, args.os_version)
    plan["resolved_from"] = {
        "template": str(args.template.resolve()),
        "template_sha256": sha256_file(args.template),
        "model_lock": str(args.model_lock.resolve()),
        "model_lock_sha256": sha256_file(args.model_lock),
        "benchmark_lock": str(args.benchmark_lock.resolve()),
        "benchmark_lock_sha256": sha256_file(args.benchmark_lock),
    }
    write_json(args.output, plan)
    findings = validate_plan(load_plan(args.output), allow_unresolved=False, verify_files=True)
    errors = [finding for finding in findings if finding["level"] == "error"]
    if errors:
        args.output.unlink(missing_ok=True)
        detail = "; ".join(f"{item['field']}: {item['message']}" for item in errors[:5])
        raise ResolutionError(f"resolved plan failed validation and was removed: {detail}")
    print(f"wrote validated execution plan: {args.output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ResolutionError, ExperimentPlanError) as exc:
        print(f"ODSafetyEval plan resolution error: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
