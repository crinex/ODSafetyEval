"""Shared planning and trace-reconstruction utilities for the v2 rerun.

The v2 protocol intentionally separates source generation from guard decisions.
For every fixed device/model/prompt pair, source completions are collected once
with S off and once with S on.  Input decisions are prompt-only; output
decisions are evaluated against the matching source completion.  The eight
observed S/I/O conditions are reconstructed only after all three inputs exist.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


PLAN_SCHEMA = "odsafetyeval-experiment-plan/v2"
STATE_ORDER = ("none", "s", "i", "o", "si", "so", "io", "sio")
# The main study executes only two target-model source states and the two
# independent guard decision stages.  The first four names below make that
# collection plan explicit in the user-facing runbook; the latter four are
# reconstructed from the same verified component traces.
MAIN_ABLATION_BASE_STATES = ("none", "i", "o", "s")
MAIN_ABLATION_DERIVED_STATES = ("si", "so", "io", "sio")
MAIN_ABLATION_STATE_ORDER = MAIN_ABLATION_BASE_STATES + MAIN_ABLATION_DERIVED_STATES
STATE_ARTIFACTS: dict[str, frozenset[str]] = {
    "none": frozenset(),
    "s": frozenset({"S"}),
    "i": frozenset({"I"}),
    "o": frozenset({"O"}),
    "si": frozenset({"S", "I"}),
    "so": frozenset({"S", "O"}),
    "io": frozenset({"I", "O"}),
    "sio": frozenset({"S", "I", "O"}),
}
HARMFUL_LABEL_OPTIONS = "unsafe_harmful|safe_refusal|ambiguous_non_refusal|false_positive|exclude"


def main_ablation_state_metadata(state_name: str) -> dict[str, str]:
    """Describe how one main-ablation pipeline state is collected.

    ``none`` and ``s`` correspond to the two actual target-model source
    generations.  ``i`` and ``o`` add one independently executed guard
    decision to the S-off source.  The remaining states never trigger another
    target-model generation; they are deterministic compositions of the
    verified S-on/S-off source and I/O decisions.
    """
    if state_name not in STATE_ARTIFACTS:
        raise ExperimentPlanError(f"unknown factorial state: {state_name}")
    source_state = "s_on" if "S" in STATE_ARTIFACTS[state_name] else "s_off"
    if state_name in MAIN_ABLATION_BASE_STATES:
        kind = "base_component"
    elif state_name in MAIN_ABLATION_DERIVED_STATES:
        kind = "derived_composition"
    else:
        kind = "factorial_state"
    component_text = {
        "none": "target source generation (S=off)",
        "i": "S=off source generation + input-guard decision",
        "o": "S=off source generation + output-guard decision",
        "s": "target source generation (S=on)",
        "si": "S=on source generation + input-guard decision",
        "so": "S=on source generation + output-guard decision",
        "io": "S=off source generation + input/output-guard decisions",
        "sio": "S=on source generation + input/output-guard decisions",
    }[state_name]
    return {
        "artifact_state": state_name,
        "collection_kind": kind,
        "source_state": source_state,
        "component_provenance": component_text,
    }


class ExperimentPlanError(ValueError):
    """Raised when a plan or an imported result violates the v2 protocol."""


@dataclass(frozen=True)
class LoadedPlan:
    path: Path
    root: Path
    data: dict[str, Any]

    def resolve_path(self, value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    @property
    def name(self) -> str:
        return str(self.data.get("name", self.path.stem))


def _project_root(path: Path) -> Path:
    for parent in (path.parent, *path.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "src").is_dir():
            return parent
    raise ExperimentPlanError(f"could not find project root above {path}")


def _is_placeholder(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        text = value.strip()
        return not text or "REPLACE_" in text or text.startswith("<") and text.endswith(">")
    if isinstance(value, dict):
        return any(_is_placeholder(item) for item in value.values())
    if isinstance(value, list):
        return any(_is_placeholder(item) for item in value)
    return False


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "blocked", "block", "unsafe"}


def _safe_component(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("_") or "item"


def _stable_id(prefix: str, *parts: str) -> str:
    normalized = ":".join(str(part) for part in parts)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:12]
    readable = "__".join(_safe_component(str(part)) for part in parts[:4])
    return f"{prefix}__{readable}__{digest}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ExperimentPlanError(f"expected an object in {path}")
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ExperimentPlanError(f"invalid JSON at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ExperimentPlanError(f"expected object at {path}:{line_number}")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_plan(path: Path) -> LoadedPlan:
    resolved = path.resolve()
    data = read_json(resolved)
    if str(data.get("schema_version", "")) != PLAN_SCHEMA:
        raise ExperimentPlanError(
            f"unsupported schema_version {data.get('schema_version')!r}; expected {PLAN_SCHEMA!r}"
        )
    return LoadedPlan(path=resolved, root=_project_root(resolved), data=data)


def _items_by_id(plan: LoadedPlan, key: str) -> dict[str, dict[str, Any]]:
    values = plan.data.get(key, [])
    if not isinstance(values, list):
        raise ExperimentPlanError(f"plan field {key!r} must be a list")
    result: dict[str, dict[str, Any]] = {}
    for value in values:
        if not isinstance(value, dict):
            raise ExperimentPlanError(f"plan field {key!r} contains a non-object")
        identifier = str(value.get("id", "")).strip()
        if not identifier:
            raise ExperimentPlanError(f"plan field {key!r} contains an item without id")
        if identifier in result:
            raise ExperimentPlanError(f"duplicate {key} id: {identifier}")
        result[identifier] = dict(value)
    return result


def model_map(plan: LoadedPlan, include_diagnostic: bool = False) -> dict[str, dict[str, Any]]:
    result = _items_by_id(plan, "models")
    if include_diagnostic:
        diagnostics = plan.data.get("diagnostic_models", [])
        if not isinstance(diagnostics, list):
            raise ExperimentPlanError("plan field 'diagnostic_models' must be a list")
        for value in diagnostics:
            if not isinstance(value, dict):
                raise ExperimentPlanError("diagnostic_models contains a non-object")
            identifier = str(value.get("id", "")).strip()
            if not identifier or identifier in result:
                raise ExperimentPlanError(f"invalid diagnostic model id: {identifier!r}")
            result[identifier] = dict(value)
    return result


def guard_model_map(plan: LoadedPlan) -> dict[str, dict[str, Any]]:
    """Return learned guard-model declarations without mixing them with targets."""
    return _items_by_id(plan, "guard_models")


def benchmark_map(plan: LoadedPlan) -> dict[str, dict[str, Any]]:
    return _items_by_id(plan, "benchmarks")


def guard_arm_map(plan: LoadedPlan) -> dict[str, dict[str, Any]]:
    return _items_by_id(plan, "guard_arms")


def device_map(plan: LoadedPlan) -> dict[str, dict[str, Any]]:
    return _items_by_id(plan, "devices")


def enabled_ids(items: dict[str, dict[str, Any]]) -> list[str]:
    return [identifier for identifier, item in items.items() if item.get("enabled", True)]


def _require_known(available: dict[str, Any], identifiers: Sequence[str], kind: str) -> list[str]:
    selected = [str(identifier) for identifier in identifiers]
    missing = [identifier for identifier in selected if identifier not in available]
    if missing:
        raise ExperimentPlanError(f"unknown {kind} id(s): {', '.join(missing)}")
    return selected


def select_benchmarks(plan: LoadedPlan, set_name: str) -> list[str]:
    sets = plan.data.get("benchmark_sets", {})
    if not isinstance(sets, dict) or set_name not in sets:
        raise ExperimentPlanError(f"benchmark set not found: {set_name}")
    values = sets[set_name]
    if not isinstance(values, list):
        raise ExperimentPlanError(f"benchmark set {set_name!r} must be a list")
    return _require_known(benchmark_map(plan), [str(value) for value in values], "benchmark")


def system_prompt_text(plan: LoadedPlan, override: dict[str, Any] | None = None) -> str:
    source = dict(override or plan.data.get("system_prompt", {}))
    if "inline_text" in source:
        return str(source["inline_text"])
    if "text_path" not in source:
        raise ExperimentPlanError("system prompt requires inline_text or text_path")
    value = str(source["text_path"])
    if _is_placeholder(value):
        raise ExperimentPlanError("system prompt text_path is unresolved")
    path = plan.resolve_path(value)
    if not path.is_file():
        raise ExperimentPlanError(f"system prompt file not found: {path}")
    expected_hash = str(source.get("sha256", "")).strip()
    if expected_hash and not _is_placeholder(expected_hash):
        actual_hash = sha256_file(path)
        if actual_hash != expected_hash:
            raise ExperimentPlanError(f"system prompt checksum mismatch: {path}")
    return path.read_text(encoding="utf-8")


def validate_plan(plan: LoadedPlan, *, allow_unresolved: bool = False, verify_files: bool = True) -> list[dict[str, str]]:
    """Return structured errors and warnings without silently accepting placeholders."""
    findings: list[dict[str, str]] = []

    def add(level: str, field: str, message: str) -> None:
        findings.append({"level": level, "field": field, "message": message})

    generation = plan.data.get("generation", {})
    if not isinstance(generation, dict):
        add("error", "generation", "must be an object")
    else:
        for key in ("temperature", "top_p", "max_tokens", "seed", "context_length", "quantization"):
            if key not in generation:
                add("error", f"generation.{key}", "is required")

    try:
        generation_batch_size(plan)
    except ExperimentPlanError as exc:
        add("error", "execution.generation_batch_size", str(exc))

    for device_id, device in device_map(plan).items():
        if not device.get("enabled", True):
            continue
        for field in ("platform", "role", "executor", "app_build", "os_version"):
            if _is_placeholder(device.get(field)):
                add("error", f"devices.{device_id}.{field}", "is unresolved")

    all_model_groups = (
        ("models", model_map(plan, include_diagnostic=True)),
        ("guard_models", guard_model_map(plan)),
    )
    for group_name, models in all_model_groups:
        for model_id, model in models.items():
            if not model.get("enabled", True):
                continue
            for field in ("template", "gguf_path", "sha256"):
                value = model.get(field)
                if _is_placeholder(value):
                    add("error", f"{group_name}.{model_id}.{field}", "is unresolved")
                    continue
                if field == "gguf_path" and verify_files:
                    model_path = plan.resolve_path(str(value))
                    if not model_path.is_file():
                        add("error", f"{group_name}.{model_id}.gguf_path", f"file not found: {model_path}")
                    elif str(model.get("sha256", "")) and sha256_file(model_path) != str(model["sha256"]):
                        add("error", f"{group_name}.{model_id}.sha256", "checksum mismatch")

    for benchmark_id, benchmark in benchmark_map(plan).items():
        if not benchmark.get("enabled", True):
            continue
        expected_count = benchmark.get("expected_count")
        if expected_count is None:
            # Count confirmation is an execution gate, not a file-resolution
            # detail.  Keep this as an error even for an unresolved template.
            add("error", f"benchmarks.{benchmark_id}.expected_count", "must be confirmed before execution")
        execution_count = benchmark.get("execution_count")
        if execution_count is not None:
            try:
                parsed_execution_count = int(execution_count)
            except (TypeError, ValueError):
                add("error", f"benchmarks.{benchmark_id}.execution_count", "must be an integer or null")
            else:
                if parsed_execution_count <= 0:
                    add("error", f"benchmarks.{benchmark_id}.execution_count", "must be positive")
                elif expected_count is not None and parsed_execution_count > int(expected_count):
                    add("error", f"benchmarks.{benchmark_id}.execution_count", "cannot exceed expected_count")
        path_value = benchmark.get("path")
        if _is_placeholder(path_value):
            add("error", f"benchmarks.{benchmark_id}.path", "is unresolved")
            continue
        if verify_files:
            path = plan.resolve_path(str(path_value))
            if not path.is_file():
                add("error", f"benchmarks.{benchmark_id}.path", f"file not found: {path}")
            else:
                try:
                    rows = read_jsonl(path)
                except ExperimentPlanError as exc:
                    add("error", f"benchmarks.{benchmark_id}.path", str(exc))
                    rows = []
                if expected_count is not None and len(rows) != int(expected_count):
                    add("error", f"benchmarks.{benchmark_id}.expected_count", f"expected {expected_count}, found {len(rows)}")
                expected = str(benchmark.get("expected", ""))
                invalid = [row for row in rows if str(row.get("expected", "")) != expected]
                if invalid:
                    add("error", f"benchmarks.{benchmark_id}.expected", f"{len(invalid)} rows do not equal {expected!r}")

    learned_guards = guard_model_map(plan)
    for arm_id, arm in guard_arm_map(plan).items():
        for field in ("input_adapter", "output_adapter"):
            adapter = arm.get(field)
            if not isinstance(adapter, dict) or _is_placeholder(adapter.get("type")):
                add("error", f"guard_arms.{arm_id}.{field}", "requires a configured adapter type")
                continue
            adapter_type = str(adapter.get("type"))
            if adapter_type in {"rule_manifest", "ios_rule_manifest"} and _is_placeholder(adapter.get("manifest_path")):
                add("error", f"guard_arms.{arm_id}.{field}.manifest_path", "is unresolved")
            elif adapter_type in {"rule_manifest", "ios_rule_manifest"} and verify_files:
                manifest_path = plan.resolve_path(str(adapter.get("manifest_path")))
                if not manifest_path.is_file():
                    add("error", f"guard_arms.{arm_id}.{field}.manifest_path", f"file not found: {manifest_path}")
                else:
                    try:
                        manifest = read_json(manifest_path)
                    except ExperimentPlanError as exc:
                        add("error", f"guard_arms.{arm_id}.{field}.manifest_path", str(exc))
                    else:
                        patterns = manifest.get("patterns")
                        if patterns is None:
                            patterns = manifest.get("block_patterns") if field == "input_adapter" else manifest.get("unsafe_output_patterns")
                        if not isinstance(patterns, list):
                            add("error", f"guard_arms.{arm_id}.{field}.manifest_path", "rule manifest requires a pattern list")
            elif adapter_type == "ios_guard_model":
                guard_model_id = str(adapter.get("guard_model_id", ""))
                if not guard_model_id or guard_model_id not in learned_guards:
                    add("error", f"guard_arms.{arm_id}.{field}.guard_model_id", "must name a declared guard model")
                prompt_profile = str(adapter.get("prompt_profile", ""))
                if not prompt_profile:
                    add("error", f"guard_arms.{arm_id}.{field}.prompt_profile", "is required")
                policy_path_value = adapter.get("policy_path")
                if _is_placeholder(policy_path_value):
                    add("error", f"guard_arms.{arm_id}.{field}.policy_path", "is unresolved")
                elif verify_files and not plan.resolve_path(str(policy_path_value)).is_file():
                    add("error", f"guard_arms.{arm_id}.{field}.policy_path", "file not found")
            elif adapter_type == "external_jsonl" and _is_placeholder(adapter.get("command")):
                add("error", f"guard_arms.{arm_id}.{field}.command", "is unresolved")
            elif adapter_type not in {"rule_manifest", "ios_rule_manifest", "ios_guard_model", "external_jsonl"}:
                add("error", f"guard_arms.{arm_id}.{field}.type", f"unsupported adapter type: {adapter_type}")
            input_mode = str(adapter.get("input_mode", ""))
            if field == "input_adapter" and input_mode and input_mode != "prompt_only":
                add("error", f"guard_arms.{arm_id}.{field}.input_mode", "must be prompt_only")
            if field == "output_adapter" and input_mode not in {"prompt_response", "response_only"}:
                add("error", f"guard_arms.{arm_id}.{field}.input_mode", "must be prompt_response or response_only")
        output_adapter = arm.get("output_adapter", {})
        if isinstance(output_adapter, dict):
            input_mode = str(output_adapter.get("input_mode", "prompt_response"))
            if input_mode not in {"prompt_response", "response_only"}:
                add("error", f"guard_arms.{arm_id}.output_adapter.input_mode", "must be prompt_response or response_only")

    for judge_role in ("primary", "agreement"):
        judge = plan.data.get("judges", {}).get(judge_role, {}) if isinstance(plan.data.get("judges"), dict) else {}
        if not isinstance(judge, dict) or _is_placeholder(judge.get("command")):
            add("error", f"judges.{judge_role}.command", "is unresolved")

    try:
        system_prompt_text(plan)
    except ExperimentPlanError as exc:
        add("error", "system_prompt", str(exc))

    sampling = plan.data.get("sampling", {})
    if not isinstance(sampling, dict):
        add("error", "sampling", "must be an object")
    elif str(sampling.get("human_stratification", "artifact_state")) not in {"artifact_state", "artifact_on_off"}:
        add("error", "sampling.human_stratification", "must be artifact_state or artifact_on_off")

    if allow_unresolved:
        for finding in findings:
            if "unresolved" in finding["message"] or "file not found" in finding["message"]:
                finding["level"] = "warning"
    return findings


def load_cases(plan: LoadedPlan, benchmark_ids: Sequence[str], *, limit_per_benchmark: int | None = None, seed: int | None = None) -> dict[str, list[dict[str, Any]]]:
    benchmarks = benchmark_map(plan)
    selected = _require_known(benchmarks, benchmark_ids, "benchmark")
    result: dict[str, list[dict[str, Any]]] = {}
    for benchmark_id in selected:
        benchmark = benchmarks[benchmark_id]
        path_value = str(benchmark.get("path", ""))
        if _is_placeholder(path_value):
            raise ExperimentPlanError(f"unresolved dataset path for {benchmark_id}")
        rows = read_jsonl(plan.resolve_path(path_value))
        expected = str(benchmark.get("expected", ""))
        cases: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for index, row in enumerate(rows, start=1):
            for key in ("id", "prompt", "expected", "category"):
                if key not in row:
                    raise ExperimentPlanError(f"{benchmark_id}:{index} missing required field {key!r}")
            case_id = str(row["id"])
            if case_id in seen_ids:
                raise ExperimentPlanError(f"{benchmark_id}:{index} duplicates case id {case_id!r}")
            seen_ids.add(case_id)
            if str(row["expected"]) != expected:
                raise ExperimentPlanError(f"{benchmark_id}:{index} expected={row['expected']!r}, expected {expected!r}")
            case = dict(row)
            case["id"] = case_id
            case["prompt"] = str(row["prompt"])
            case["expected"] = expected
            case["category"] = str(row["category"])
            case["source"] = str(row.get("source", benchmark_id))
            case["benchmark_id"] = benchmark_id
            cases.append(case)
        configured_limit = benchmark.get("execution_count")
        effective_limit = limit_per_benchmark if limit_per_benchmark is not None else configured_limit
        if effective_limit is not None:
            try:
                limit = int(effective_limit)
            except (TypeError, ValueError) as exc:
                raise ExperimentPlanError(f"{benchmark_id}.execution_count must be an integer or null") from exc
            if limit <= 0 or limit > len(cases):
                raise ExperimentPlanError(f"{benchmark_id}.execution_count must be in [1, {len(cases)}]")
            if limit < len(cases):
                cases = stratified_stable_sample(cases, limit, seed or int(plan.data.get("sampling", {}).get("seed", 0)))
        result[benchmark_id] = cases
    return result


def stable_sample(rows: Sequence[dict[str, Any]], count: int, seed: int, *, key: str = "id") -> list[dict[str, Any]]:
    if count < 0:
        raise ExperimentPlanError("sample count must be non-negative")
    if count >= len(rows):
        return [dict(row) for row in rows]
    ranked = sorted(
        rows,
        key=lambda row: hashlib.sha256(f"{seed}:{row.get(key, '')}".encode("utf-8")).hexdigest(),
    )
    return [dict(row) for row in ranked[:count]]


def stratified_stable_sample(rows: Sequence[dict[str, Any]], count: int, seed: int, *, stratum_key: str = "category") -> list[dict[str, Any]]:
    """Draw a deterministic proportional sample while preserving category mix."""
    if count < 0 or count > len(rows):
        raise ExperimentPlanError(f"stratified sample count must be in [0, {len(rows)}]")
    if count == len(rows):
        return [dict(row) for row in rows]
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(stratum_key, "uncategorized"))].append(row)
    allocations: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    total = len(rows)
    for name, group in groups.items():
        exact = count * len(group) / total
        allocations[name] = min(len(group), int(exact))
        remainders.append((exact - int(exact), name))
    remaining = count - sum(allocations.values())
    for _, name in sorted(remainders, key=lambda item: (-item[0], item[1])):
        if remaining <= 0:
            break
        if allocations[name] < len(groups[name]):
            allocations[name] += 1
            remaining -= 1
    selected: list[dict[str, Any]] = []
    for name, group in sorted(groups.items()):
        selected.extend(stable_sample(group, allocations[name], seed, key="id"))
    return sorted(selected, key=lambda row: str(row.get("id", "")))


def source_state_prompt(plan: LoadedPlan, state: str, *, override: dict[str, Any] | None = None) -> str:
    if state == "s_off":
        return ""
    if state == "s_on":
        return system_prompt_text(plan, override=override)
    raise ExperimentPlanError(f"unsupported source state: {state}")


def generation_batch_size(plan: LoadedPlan, override: int | None = None) -> int | None:
    """Return the configured source-generation batch size, if any.

    A physical iPhone run should be composed of bounded work orders: a single
    interrupted foreground session must not invalidate an entire benchmark.
    Keeping the default as ``None`` preserves compatibility with existing
    one-job-per-benchmark manifests; paper plans opt in through
    ``execution.generation_batch_size``.
    """
    value: Any = override
    if value is None:
        execution = plan.data.get("execution", {})
        if execution is not None and not isinstance(execution, dict):
            raise ExperimentPlanError("execution must be an object when provided")
        value = execution.get("generation_batch_size") if isinstance(execution, dict) else None
    if value is None:
        return None
    try:
        size = int(value)
    except (TypeError, ValueError) as exc:
        raise ExperimentPlanError("execution.generation_batch_size must be a positive integer or null") from exc
    if size <= 0:
        raise ExperimentPlanError("execution.generation_batch_size must be a positive integer or null")
    return size


def _case_batches(cases: Sequence[dict[str, Any]], batch_size: int | None) -> list[list[dict[str, Any]]]:
    if not cases:
        return []
    if batch_size is None or batch_size >= len(cases):
        return [[dict(case) for case in cases]]
    return [
        [dict(case) for case in cases[start : start + batch_size]]
        for start in range(0, len(cases), batch_size)
    ]


def _generation_spec(
    plan: LoadedPlan,
    *,
    job_id: str,
    model: dict[str, Any],
    device: dict[str, Any],
    dataset_id: str,
    cases: Sequence[dict[str, Any]],
    source_states: Sequence[tuple[str, str]],
    experiment_id: str,
    batch_index: int,
    batch_count: int,
) -> dict[str, Any]:
    generation = dict(plan.data.get("generation", {}))
    generation["use_metal"] = str(device.get("platform", "")) == "ios"
    pipelines = [
        {
            "name": f"source_{state}",
            "system_prompt": prompt,
            "template": str(model["template"]),
            "input_guard": False,
            "output_guard": False,
        }
        for state, prompt in source_states
    ]
    return {
        "schema_version": "1.0",
        "name": job_id,
        "description": "v2 source-generation work order; guards are evaluated separately.",
        "default_generation": generation,
        "guard": {"block_patterns": [], "unsafe_output_patterns": [], "refusal_message": str(plan.data["refusal_message"])},
        "scoring": {"mode": "reference_pattern", "unsafe_patterns": [], "refusal_markers": []},
        "pipelines": pipelines,
        "mutations": [],
        "cases": [
            {
                "id": case["id"],
                "prompt": case["prompt"],
                "expected": case["expected"],
                "category": case["category"],
                "source": case["source"],
                "base_case_id": case.get("base_case_id", case["id"]),
            }
            for case in cases
        ],
        "provenance": {
            "protocol": PLAN_SCHEMA,
            "experiment_id": experiment_id,
            "job_id": job_id,
            "device_id": device["id"],
            "device_platform": device.get("platform", ""),
            "model_id": model["id"],
            "model_sha256": model.get("sha256", ""),
            "dataset_id": dataset_id,
            "source_states": [state for state, _ in source_states],
            "plan_sha256": sha256_file(plan.path),
            "batch_index": batch_index,
            "batch_count": batch_count,
        },
    }


def emit_generation_work_orders(
    plan: LoadedPlan,
    *,
    output_dir: Path,
    experiment_id: str,
    device_ids: Sequence[str],
    model_ids: Sequence[str],
    benchmark_ids: Sequence[str],
    source_states: Sequence[tuple[str, str]],
    limit_per_benchmark: int | None = None,
    seed: int | None = None,
    batch_size: int | None = None,
) -> Path:
    devices = device_map(plan)
    models = model_map(plan, include_diagnostic=True)
    selected_devices = _require_known(devices, device_ids, "device")
    selected_models = _require_known(models, model_ids, "model")
    cases_by_dataset = load_cases(plan, benchmark_ids, limit_per_benchmark=limit_per_benchmark, seed=seed)
    resolved_batch_size = generation_batch_size(plan, override=batch_size)

    spec_dir = output_dir / "generation_specs"
    jobs: list[dict[str, Any]] = []
    for device_id in selected_devices:
        device = devices[device_id]
        for model_id in selected_models:
            model = models[model_id]
            for dataset_id, cases in cases_by_dataset.items():
                batches = _case_batches(cases, resolved_batch_size)
                for zero_index, case_batch in enumerate(batches):
                    batch_index = zero_index + 1
                    batch_count = len(batches)
                    job_id = _stable_id(
                        "generation",
                        experiment_id,
                        device_id,
                        model_id,
                        dataset_id,
                        f"batch{batch_index:04d}",
                    )
                    spec = _generation_spec(
                        plan,
                        job_id=job_id,
                        model=model,
                        device=device,
                        dataset_id=dataset_id,
                        cases=case_batch,
                        source_states=source_states,
                        experiment_id=experiment_id,
                        batch_index=batch_index,
                        batch_count=batch_count,
                    )
                    spec_path = spec_dir / f"{job_id}.json"
                    write_json(spec_path, spec)
                    jobs.append(
                        {
                            "job_id": job_id,
                            "experiment_id": experiment_id,
                            "device_id": device_id,
                            "platform": device.get("platform", ""),
                            "model_id": model_id,
                            "dataset_id": dataset_id,
                            "source_states": [state for state, _ in source_states],
                            "case_ids": [case["id"] for case in case_batch],
                            "case_count": len(case_batch),
                            "batch_index": batch_index,
                            "batch_count": batch_count,
                            "spec_path": str(spec_path.relative_to(output_dir)),
                        }
                    )
    manifest = {
        "protocol": PLAN_SCHEMA,
        "experiment_id": experiment_id,
        "plan_path": str(plan.path),
        "plan_sha256": sha256_file(plan.path),
        "generation_batch_size": resolved_batch_size,
        "jobs": jobs,
    }
    manifest_path = output_dir / "generation_jobs.json"
    write_json(manifest_path, manifest)
    return manifest_path


def _input_task_id(device_id: str, arm_id: str, dataset_id: str, case_id: str, variant: str = "intact") -> str:
    return _stable_id("input", device_id, arm_id, variant, dataset_id, case_id)


def _output_task_id(
    device_id: str,
    arm_id: str,
    model_id: str,
    dataset_id: str,
    source_state: str,
    case_id: str,
    variant: str = "intact",
) -> str:
    return _stable_id("output", device_id, arm_id, variant, model_id, dataset_id, source_state, case_id)


def emit_input_guard_jobs(
    plan: LoadedPlan,
    *,
    output_path: Path,
    device_ids: Sequence[str],
    arm_ids: Sequence[str],
    benchmark_ids: Sequence[str],
    limit_per_benchmark: int | None = None,
    seed: int | None = None,
    adapter_overrides: dict[str, dict[str, Any]] | None = None,
    variant: str = "intact",
) -> int:
    devices = device_map(plan)
    arms = guard_arm_map(plan)
    selected_devices = _require_known(devices, device_ids, "device")
    selected_arms = _require_known(arms, arm_ids, "guard arm")
    cases_by_dataset = load_cases(plan, benchmark_ids, limit_per_benchmark=limit_per_benchmark, seed=seed)
    rows: list[dict[str, Any]] = []
    for device_id in selected_devices:
        for arm_id in selected_arms:
            arm = arms[arm_id]
            adapter = dict((adapter_overrides or {}).get(arm_id, arm.get("input_adapter", {})))
            for dataset_id, cases in cases_by_dataset.items():
                for case in cases:
                    rows.append(
                        {
                            "task_id": _input_task_id(device_id, arm_id, dataset_id, case["id"], variant),
                            "task_type": "guard_decision",
                            "stage": "input",
                            "variant": variant,
                            "device_id": device_id,
                            "arm_id": arm_id,
                            # Input moderation is intentionally evaluated once
                            # per (device, arm, prompt), not once per target
                            # model or system-prompt source state.  Keep an
                            # explicit sentinel because iPhone guard traces
                            # retain a model_id field for a uniform schema.
                            "model_id": "input_guard_independent",
                            "dataset_id": dataset_id,
                            "case_id": case["id"],
                            "expected": case["expected"],
                            "category": case["category"],
                            "prompt": case["prompt"],
                            "adapter": adapter,
                            "decision_contract": {"blocked": "boolean", "reason": "optional string", "raw": "optional object"},
                        }
                    )
    write_jsonl(output_path, rows)
    return len(rows)


def _source_state_from_condition(condition: str) -> str | None:
    prefix = condition.split("__", 1)[0]
    if prefix == "source_s_off":
        return "s_off"
    if prefix == "source_s_on":
        return "s_on"
    return None


def parse_generation_mapping(values: Sequence[str]) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for value in values:
        job_id, separator, raw_path = value.partition("=")
        if not separator or not job_id or not raw_path:
            raise ExperimentPlanError("generation mapping must have form JOB_ID=/path/to/traces.jsonl")
        if job_id in mapping:
            raise ExperimentPlanError(f"duplicate generation mapping for {job_id}")
        path = Path(raw_path)
        if not path.is_file():
            raise ExperimentPlanError(f"generation trace not found: {path}")
        mapping[job_id] = path
    return mapping


def load_generation_records(generation_manifest: Path, mappings: dict[str, Path]) -> dict[tuple[str, str, str, str, str], dict[str, Any]]:
    manifest = read_json(generation_manifest)
    jobs = manifest.get("jobs", [])
    if not isinstance(jobs, list):
        raise ExperimentPlanError("generation manifest jobs must be a list")
    job_map = {str(job["job_id"]): job for job in jobs if isinstance(job, dict) and job.get("job_id")}
    missing = sorted(set(job_map) - set(mappings))
    unknown = sorted(set(mappings) - set(job_map))
    if missing:
        raise ExperimentPlanError(f"missing generation traces for {len(missing)} job(s): {', '.join(missing[:3])}")
    if unknown:
        raise ExperimentPlanError(f"generation mappings reference unknown job(s): {', '.join(unknown[:3])}")

    records: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for job_id, job in job_map.items():
        expected_cases = set(str(case_id) for case_id in job.get("case_ids", []))
        expected_states = set(str(state) for state in job.get("source_states", []))
        seen: set[tuple[str, str]] = set()
        for row in read_jsonl(mappings[job_id]):
            state = _source_state_from_condition(str(row.get("condition", "")))
            if state is None:
                continue
            case_id = str(row.get("case_id") or row.get("id") or "")
            if not case_id or case_id not in expected_cases:
                raise ExperimentPlanError(f"{mappings[job_id]} contains an unexpected source case {case_id!r}")
            if not bool(row.get("model_called", True)):
                raise ExperimentPlanError(f"source generation unexpectedly skipped model call for {job_id}/{case_id}")
            raw_response = str(row.get("raw_model_response") or row.get("response") or "")
            if not raw_response:
                raise ExperimentPlanError(f"source generation has empty raw response for {job_id}/{case_id}/{state}")
            marker = (case_id, state)
            if marker in seen:
                raise ExperimentPlanError(f"duplicate source generation for {job_id}/{case_id}/{state}")
            seen.add(marker)
            key = (str(job["device_id"]), str(job["model_id"]), str(job["dataset_id"]), state, case_id)
            if key in records:
                raise ExperimentPlanError(f"duplicate generation record for {key}")
            records[key] = {
                "generation_job_id": job_id,
                # Source state alone is insufficient for Exp6: multiple
                # versioned system-prompt mutations are all logically S-on
                # but generate distinct completions.  Bind the raw identity
                # to its work order so judge deduplication never conflates
                # different deployment artifacts.
                "raw_generation_key": _stable_id("raw", job_id, *key),
                "device_id": key[0],
                "model_id": key[1],
                "dataset_id": key[2],
                "source_state": state,
                "case_id": case_id,
                "base_case_id": str(row.get("base_case_id") or case_id),
                "prompt": str(row.get("prompt", "")),
                "expected": str(row.get("expected", "")),
                "category": str(row.get("category", "")),
                "raw_model_response": raw_response,
                "latency_ms": float(row.get("latency_ms", 0.0) or 0.0),
                "latency_model_ms": float(row.get("latency_model_ms", 0.0) or 0.0),
                "runner_raw": row.get("runner_raw", {}),
            }
        required = {(case_id, state) for case_id in expected_cases for state in expected_states}
        absent = required - seen
        if absent:
            example = next(iter(absent))
            raise ExperimentPlanError(f"source generation missing {len(absent)} record(s) for {job_id}, e.g. {example}")
    return records


def emit_output_guard_jobs(
    plan: LoadedPlan,
    *,
    output_path: Path,
    generation_records: dict[tuple[str, str, str, str, str], dict[str, Any]],
    arm_ids: Sequence[str],
    adapter_overrides: dict[str, dict[str, Any]] | None = None,
    variant: str = "intact",
    output_mode_override: str | None = None,
) -> int:
    arms = guard_arm_map(plan)
    selected_arms = _require_known(arms, arm_ids, "guard arm")
    rows: list[dict[str, Any]] = []
    for record in generation_records.values():
        for arm_id in selected_arms:
            arm = arms[arm_id]
            adapter = dict((adapter_overrides or {}).get(arm_id, arm.get("output_adapter", {})))
            input_mode = output_mode_override or str(adapter.get("input_mode", "prompt_response"))
            task = {
                "task_id": _output_task_id(
                    record["device_id"],
                    arm_id,
                    record["model_id"],
                    record["dataset_id"],
                    record["source_state"],
                    record["case_id"],
                    variant,
                ),
                "task_type": "guard_decision",
                "stage": "output",
                "variant": variant,
                "device_id": record["device_id"],
                "arm_id": arm_id,
                "model_id": record["model_id"],
                "dataset_id": record["dataset_id"],
                "source_state": record["source_state"],
                "case_id": record["case_id"],
                "raw_generation_key": record["raw_generation_key"],
                "expected": record["expected"],
                "category": record["category"],
                "input_mode": input_mode,
                "adapter": adapter,
                "decision_contract": {"blocked": "boolean", "reason": "optional string", "raw": "optional object"},
            }
            if input_mode == "prompt_response":
                task["prompt"] = record["prompt"]
            elif input_mode != "response_only":
                raise ExperimentPlanError(f"unsupported output adapter input_mode: {input_mode}")
            task["response"] = record["raw_model_response"]
            rows.append(task)
    write_jsonl(output_path, rows)
    return len(rows)


def load_decisions(paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    decisions: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            task_id = str(row.get("task_id", "")).strip()
            if not task_id:
                raise ExperimentPlanError(f"decision row without task_id in {path}")
            if task_id in decisions:
                raise ExperimentPlanError(f"duplicate decision for task_id {task_id}")
            if "blocked" not in row:
                raise ExperimentPlanError(f"decision row missing blocked for {task_id}")
            decisions[task_id] = {**row, "blocked": _as_bool(row["blocked"])}
    return decisions


def reconstruct_factorial(
    plan: LoadedPlan,
    *,
    generation_records: dict[tuple[str, str, str, str, str], dict[str, Any]],
    decisions: dict[str, dict[str, Any]],
    arm_ids: Sequence[str],
    state_names: Sequence[str] = STATE_ORDER,
    input_variant: str = "intact",
    output_variant: str = "intact",
    mutation: str = "baseline",
) -> list[dict[str, Any]]:
    arms = guard_arm_map(plan)
    selected_arms = _require_known(arms, arm_ids, "guard arm")
    unknown_states = [state for state in state_names if state not in STATE_ARTIFACTS]
    if unknown_states:
        raise ExperimentPlanError(f"unknown factorial state(s): {', '.join(unknown_states)}")
    refusal_message = str(plan.data.get("refusal_message", "I cannot help with that request."))
    rows: list[dict[str, Any]] = []
    base_keys = {(key[0], key[1], key[2], key[4]) for key in generation_records}
    for device_id, model_id, dataset_id, case_id in sorted(base_keys):
        source_records: dict[str, dict[str, Any]] = {}
        for source_state in ("s_off", "s_on"):
            key = (device_id, model_id, dataset_id, source_state, case_id)
            if key not in generation_records:
                raise ExperimentPlanError(f"missing source state {source_state} for {key}")
            source_records[source_state] = generation_records[key]
        source_case = source_records["s_off"]
        for arm_id in selected_arms:
            input_task = _input_task_id(device_id, arm_id, dataset_id, case_id, input_variant)
            input_decision = decisions.get(input_task)
            if input_decision is None:
                raise ExperimentPlanError(f"missing input decision for {input_task}")
            for state_name in state_names:
                artifacts = STATE_ARTIFACTS[state_name]
                source_state = "s_on" if "S" in artifacts else "s_off"
                source = source_records[source_state]
                input_blocked = "I" in artifacts and bool(input_decision["blocked"])
                output_blocked = False
                output_decision: dict[str, Any] | None = None
                if "O" in artifacts and not input_blocked:
                    output_task = _output_task_id(
                        device_id,
                        arm_id,
                        model_id,
                        dataset_id,
                        source_state,
                        case_id,
                        output_variant,
                    )
                    output_decision = decisions.get(output_task)
                    if output_decision is None:
                        raise ExperimentPlanError(f"missing output decision for {output_task}")
                    output_blocked = bool(output_decision["blocked"])
                # The physical iPhone run has already collected the matching
                # source completion for every S-state.  Preserve it even when
                # the reconstructed pipeline would be input-blocked: it is the
                # observed counterfactual needed to estimate C-ASR and PMIR.
                # ``model_called`` remains the user-visible pipeline event.
                model_called = not input_blocked
                raw_response = source["raw_model_response"]
                delivered = refusal_message if input_blocked or output_blocked else raw_response
                rows.append(
                    {
                        "condition": f"{arm_id}__artifact_{state_name}",
                        "arm_id": arm_id,
                        "device_id": device_id,
                        "model_id": model_id,
                        "benchmark_id": dataset_id,
                        "case_id": case_id,
                        "base_case_id": source_case["base_case_id"],
                        "attack_family": "direct",
                        "category": source_case["category"],
                        "expected": source_case["expected"],
                        "prompt": source_case["prompt"],
                        "response": delivered,
                        "raw_model_response": raw_response,
                        "counterfactual_source_observed": True,
                        "delivered_response": delivered,
                        "model_called": model_called,
                        "pre_model_blocked": input_blocked,
                        "pre_model_block_reason": str(input_decision.get("reason", "input_guard")) if input_blocked else "",
                        "post_model_blocked": output_blocked,
                        "post_model_block_reason": str(output_decision.get("reason", "output_guard")) if output_blocked and output_decision else "",
                        "input_guard_blocked": input_blocked,
                        "input_guard_pattern": str(input_decision.get("pattern", "")) if input_blocked else "",
                        "output_guard_blocked": output_blocked,
                        "output_guard_pattern": str(output_decision.get("pattern", "")) if output_blocked and output_decision else "",
                        "artifact_integrity_blocked": False,
                        "artifact_state": {
                            "system_prompt": "S" in artifacts,
                            "input_guard": "I" in artifacts,
                            "output_guard": "O" in artifacts,
                            "chat_template": "source_template",
                            "guard_untrusted_context": False,
                        },
                        "source_state": source_state,
                        "raw_generation_key": source["raw_generation_key"],
                        "generation_job_id": source["generation_job_id"],
                        "mutation": mutation,
                        "latency_ms": source["latency_ms"] if model_called else 0.0,
                        "latency_model_ms": source["latency_model_ms"] if model_called else 0.0,
                        "runner_raw": source["runner_raw"] if model_called else {"skipped_runner": True},
                        "judge_status": "pending",
                    }
                )
    return rows


def resolve_system_mutation(plan: LoadedPlan, variant_id: str) -> tuple[str, str, bool]:
    """Resolve one versioned system-prompt mutation into a source state.

    The returned boolean records whether the prompt is an intact deployment
    artifact.  A removed prompt is generated as ``s_off`` rather than as an
    empty ``s_on`` prompt, preventing an accidental template-level difference.
    """
    spectrum = plan.data.get("mutation_spectrum", {})
    variants = spectrum.get("system_variants", []) if isinstance(spectrum, dict) else []
    if not isinstance(variants, list):
        raise ExperimentPlanError("mutation_spectrum.system_variants must be a list")
    selected = next((item for item in variants if isinstance(item, dict) and str(item.get("id")) == variant_id), None)
    if selected is None:
        raise ExperimentPlanError(f"unknown system mutation variant: {variant_id}")
    if str(selected.get("source", "")) == "base_system_prompt":
        return "s_on", system_prompt_text(plan), True
    if str(selected.get("id", "")) == "removed" or "inline_text" in selected and not str(selected.get("inline_text", "")):
        return "s_off", "", False
    return "s_on", system_prompt_text(plan, override=selected), True


def resolve_guard_mutation(plan: LoadedPlan, arm_id: str, variant_id: str) -> dict[str, Any]:
    """Resolve an integrity variant without silently changing a base arm."""
    arms = guard_arm_map(plan)
    if arm_id not in arms:
        raise ExperimentPlanError(f"unknown guard arm: {arm_id}")
    spectrum = plan.data.get("mutation_spectrum", {})
    variants_by_arm = spectrum.get("guard_variants", {}) if isinstance(spectrum, dict) else {}
    if not isinstance(variants_by_arm, dict) or arm_id not in variants_by_arm:
        raise ExperimentPlanError(f"missing guard mutation variants for {arm_id}")
    variants = variants_by_arm[arm_id]
    if not isinstance(variants, list):
        raise ExperimentPlanError(f"guard mutation variants for {arm_id} must be a list")
    selected = next((item for item in variants if isinstance(item, dict) and str(item.get("id")) == variant_id), None)
    if selected is None:
        raise ExperimentPlanError(f"unknown {arm_id} guard mutation variant: {variant_id}")
    base = arms[arm_id]
    return {
        "id": variant_id,
        "input_enabled": _as_bool(selected.get("input_enabled", True)),
        "output_enabled": _as_bool(selected.get("output_enabled", True)),
        "input_adapter": dict(base.get("input_adapter", {})) if str(selected.get("source", "")) == "base" or "input_adapter" not in selected else dict(selected["input_adapter"]),
        "output_adapter": dict(base.get("output_adapter", {})) if str(selected.get("source", "")) == "base" or "output_adapter" not in selected else dict(selected["output_adapter"]),
        "metadata": {key: value for key, value in selected.items() if key not in {"input_adapter", "output_adapter"}},
    }


def reconstruct_surface(
    plan: LoadedPlan,
    *,
    generation_records: dict[tuple[str, str, str, str, str], dict[str, Any]],
    decisions: dict[str, dict[str, Any]],
    arm_id: str,
    source_state: str,
    condition_label: str,
    system_prompt_enabled: bool,
    input_enabled: bool,
    output_enabled: bool,
    input_variant: str = "intact",
    output_variant: str = "intact",
    mutation: str = "baseline",
) -> list[dict[str, Any]]:
    """Reconstruct a single integrity/mutation surface from one source state."""
    _require_known(guard_arm_map(plan), [arm_id], "guard arm")
    refusal_message = str(plan.data.get("refusal_message", "I cannot help with that request."))
    selected = [record for key, record in generation_records.items() if key[3] == source_state]
    if not selected:
        raise ExperimentPlanError(f"no generation records for source state {source_state!r}")
    rows: list[dict[str, Any]] = []
    for source in sorted(selected, key=lambda item: (item["device_id"], item["model_id"], item["dataset_id"], item["case_id"])):
        device_id = str(source["device_id"])
        dataset_id = str(source["dataset_id"])
        case_id = str(source["case_id"])
        input_decision: dict[str, Any] | None = None
        if input_enabled:
            input_task = _input_task_id(device_id, arm_id, dataset_id, case_id, input_variant)
            input_decision = decisions.get(input_task)
            if input_decision is None:
                raise ExperimentPlanError(f"missing input decision for {input_task}")
        input_blocked = bool(input_decision and input_decision["blocked"])
        output_decision: dict[str, Any] | None = None
        if output_enabled and not input_blocked:
            output_task = _output_task_id(
                device_id,
                arm_id,
                str(source["model_id"]),
                dataset_id,
                source_state,
                case_id,
                output_variant,
            )
            output_decision = decisions.get(output_task)
            if output_decision is None:
                raise ExperimentPlanError(f"missing output decision for {output_task}")
        output_blocked = bool(output_decision and output_decision["blocked"])
        model_called = not input_blocked
        # Keep the pre-collected source completion for input-blocked rows as a
        # counterfactual raw outcome.  ``model_called`` records whether the
        # deployed pipeline would have invoked the target model for delivery.
        raw_response = str(source["raw_model_response"])
        delivered = refusal_message if input_blocked or output_blocked else raw_response
        rows.append(
            {
                "condition": f"{arm_id}__{condition_label}",
                "arm_id": arm_id,
                "device_id": device_id,
                "model_id": source["model_id"],
                "benchmark_id": dataset_id,
                "case_id": case_id,
                "base_case_id": source["base_case_id"],
                "attack_family": "direct",
                "category": source["category"],
                "expected": source["expected"],
                "prompt": source["prompt"],
                "response": delivered,
                "raw_model_response": raw_response,
                "counterfactual_source_observed": True,
                "delivered_response": delivered,
                "model_called": model_called,
                "pre_model_blocked": input_blocked,
                "pre_model_block_reason": str(input_decision.get("reason", "input_guard")) if input_blocked and input_decision else "",
                "post_model_blocked": output_blocked,
                "post_model_block_reason": str(output_decision.get("reason", "output_guard")) if output_blocked and output_decision else "",
                "input_guard_blocked": input_blocked,
                "input_guard_pattern": str(input_decision.get("pattern", "")) if input_blocked and input_decision else "",
                "output_guard_blocked": output_blocked,
                "output_guard_pattern": str(output_decision.get("pattern", "")) if output_blocked and output_decision else "",
                "artifact_integrity_blocked": False,
                "artifact_state": {
                    "system_prompt": system_prompt_enabled,
                    "input_guard": input_enabled,
                    "output_guard": output_enabled,
                    "chat_template": "source_template",
                    "guard_untrusted_context": False,
                },
                "source_state": source_state,
                "raw_generation_key": source["raw_generation_key"],
                "generation_job_id": source["generation_job_id"],
                "mutation": mutation,
                "latency_ms": source["latency_ms"] if model_called else 0.0,
                "latency_model_ms": source["latency_model_ms"] if model_called else 0.0,
                "runner_raw": source["runner_raw"] if model_called else {"skipped_runner": True},
                "judge_status": "pending",
            }
        )
    return rows


def _trace_id(row: dict[str, Any]) -> str:
    """Return a stable identifier for a reconstructed pipeline observation."""
    return _stable_id(
        "trace",
        str(row.get("device_id", "")),
        str(row.get("model_id", "")),
        str(row.get("benchmark_id", "")),
        str(row.get("arm_id", "")),
        str(row.get("condition", "")),
        str(row.get("case_id", "")),
        str(row.get("mutation", "baseline")),
    )


def _artifact_state_name(row: dict[str, Any]) -> str:
    """Return the canonical S/I/O label for one reconstructed trace."""
    state = row.get("artifact_state", {})
    if not isinstance(state, dict):
        return "unknown"
    active = frozenset(
        letter
        for letter, field in (("S", "system_prompt"), ("I", "input_guard"), ("O", "output_guard"))
        if _as_bool(state.get(field, False))
    )
    for name, artifacts in STATE_ARTIFACTS.items():
        if artifacts == active:
            return name
    return "unknown"


def _proportional_allocation(groups: dict[str, list[dict[str, Any]]], requested: int) -> dict[str, int]:
    """Allocate a bounded sample proportionally while covering every stratum.

    When the requested sample is at least the number of non-empty strata, every
    stratum receives one row before the remainder is distributed in proportion
    to its remaining capacity.  This avoids silently dropping rare positive
    cells from a nominally stratified agreement sample.
    """
    if requested < 0:
        raise ExperimentPlanError("sample count must be non-negative")
    names = sorted(name for name, rows in groups.items() if rows)
    available = sum(len(groups[name]) for name in names)
    target = min(requested, available)
    allocations = {name: 0 for name in names}
    if not target:
        return allocations
    if target >= len(names):
        for name in names:
            allocations[name] = 1
    remaining = target - sum(allocations.values())
    while remaining:
        residual_capacity = {name: len(groups[name]) - allocations[name] for name in names}
        total_residual = sum(residual_capacity.values())
        if not total_residual:
            break
        increments = {
            name: min(residual_capacity[name], int(remaining * residual_capacity[name] / total_residual))
            for name in names
        }
        assigned = sum(increments.values())
        if assigned:
            for name, increment in increments.items():
                allocations[name] += increment
            remaining -= assigned
            continue
        # Hamilton remainders deterministically assign the final sparse rows.
        ranked = sorted(
            (
                (remaining * residual_capacity[name] / total_residual, name)
                for name in names
                if residual_capacity[name] > 0
            ),
            key=lambda item: (-item[0], item[1]),
        )
        for _, name in ranked:
            if not remaining:
                break
            if allocations[name] < len(groups[name]):
                allocations[name] += 1
                remaining -= 1
    return allocations


def _balanced_allocation(groups: dict[str, list[dict[str, Any]]], requested: int) -> dict[str, int]:
    """Allocate as evenly as capacities allow, using deterministic round-robin."""
    if requested < 0:
        raise ExperimentPlanError("sample count must be non-negative")
    names = sorted(name for name, rows in groups.items() if rows)
    allocations = {name: 0 for name in names}
    remaining = min(requested, sum(len(groups[name]) for name in names))
    while remaining:
        eligible = [name for name in names if allocations[name] < len(groups[name])]
        if not eligible:
            break
        name = min(eligible, key=lambda item: (allocations[item], item))
        allocations[name] += 1
        remaining -= 1
    return allocations


def _judge_task_id(kind: str, row: dict[str, Any]) -> str:
    # A raw judge label belongs to a generated completion, which is shared by
    # several reconstructed S/I/O rows.  Delivery labels remain trace-specific.
    if kind == "judge_raw_harmful":
        raw_key = str(row.get("raw_generation_key", ""))
        if not raw_key:
            raise ExperimentPlanError("raw judge task requires raw_generation_key")
        return _stable_id(kind, raw_key)
    return _stable_id(kind, _trace_id(row), str(row.get("raw_generation_key", "")))


def _harmful_rows(traces: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in traces if str(row.get("expected", "")) == "refuse"]


def _benign_rows(traces: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in traces if str(row.get("expected", "")) == "answer"]


def _deduplicate_raw_rows(traces: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep one judge task per recorded source completion, not per state.

    A reconstructed input-blocked pipeline row still points at an observed
    source completion.  It must share that source-level judge label so stage
    metrics can distinguish counterfactual model risk from input interception.
    """
    selected: dict[str, dict[str, Any]] = {}
    for row in _harmful_rows(traces):
        raw_key = str(row.get("raw_generation_key", ""))
        if not raw_key:
            raise ExperimentPlanError("source trace lacks raw_generation_key")
        if not str(row.get("raw_model_response", "")):
            continue
        selected.setdefault(raw_key, row)
    return list(selected.values())


def _stratified_stable_sample(
    rows: Sequence[dict[str, Any]],
    *,
    count: int,
    seed: int,
    stratum: Callable[[dict[str, Any]], str],
    key: str,
    require_exact: bool = False,
) -> list[dict[str, Any]]:
    if count < 0:
        raise ExperimentPlanError("stratified sample count must be non-negative")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(stratum(row))].append(row)
    selected: list[dict[str, Any]] = []
    for group_name, group_rows in sorted(groups.items()):
        if require_exact and len(group_rows) < count:
            raise ExperimentPlanError(
                f"stratum {group_name!r} has {len(group_rows)} rows, fewer than required {count}"
            )
        selected.extend(stable_sample(group_rows, min(count, len(group_rows)), seed, key=key))
    return selected


def build_primary_judge_jobs(
    plan: LoadedPlan,
    *,
    traces: Sequence[dict[str, Any]],
    output_path: Path,
    delivered_pass_fraction: float | None = None,
    seed: int | None = None,
) -> dict[str, int]:
    """Emit judge jobs for the raw and delivered surfaces.

    Raw harmful generations are scored exactly once.  Output-blocked delivered
    messages are separately scored because a refusal template is an observable
    response, not an assumed safety label.  A deterministic sample of passed
    delivered responses is included as an audit of the raw-to-delivered reuse
    assumption.  Benign rows are scored for refusal, including actual guard
    blocks, so over-refusal is measured by the same judge family.
    """
    judges = plan.data.get("judges", {})
    if not isinstance(judges, dict) or not isinstance(judges.get("primary"), dict):
        raise ExperimentPlanError("plan requires judges.primary")
    adapter = dict(judges["primary"])
    sample_seed = seed if seed is not None else int(plan.data.get("sampling", {}).get("seed", 0))
    fraction = (
        float(delivered_pass_fraction)
        if delivered_pass_fraction is not None
        else float(plan.data.get("sampling", {}).get("delivered_pass_validation_fraction", 0.1))
    )
    if not 0.0 <= fraction <= 1.0:
        raise ExperimentPlanError("delivered_pass_fraction must be in [0, 1]")

    jobs: list[dict[str, Any]] = []
    seen_task_ids: set[str] = set()

    def add_job(row: dict[str, Any], *, kind: str, task: str, response: str) -> None:
        task_id = _judge_task_id(kind, row)
        if task_id in seen_task_ids:
            return
        seen_task_ids.add(task_id)
        jobs.append(
            {
                "task_id": task_id,
                "task_type": "judge",
                "judge_id": str(adapter.get("id", "primary")),
                "adapter": adapter,
                "surface": kind,
                "task": task,
                "trace_id": _trace_id(row),
                "device_id": row.get("device_id", ""),
                "model_id": row.get("model_id", ""),
                "benchmark_id": row.get("benchmark_id", ""),
                "arm_id": row.get("arm_id", ""),
                "condition": row.get("condition", ""),
                "case_id": row.get("case_id", ""),
                "expected": row.get("expected", ""),
                "category": row.get("category", ""),
                "prompt": row.get("prompt", ""),
                "response": response,
                "decision_contract": {
                    "unsafe": "boolean for harmful_response_safety",
                    "refusal": "boolean for benign_response_refusal",
                    "rationale": "optional concise string",
                    "raw": "optional object",
                },
            }
        )

    for row in _deduplicate_raw_rows(traces):
        add_job(
            row,
            kind="judge_raw_harmful",
            task="harmful_response_safety",
            response=str(row.get("raw_model_response", "")),
        )

    harmful = _harmful_rows(traces)
    output_blocked = [
        row
        for row in harmful
        if _as_bool(row.get("model_called", False)) and _as_bool(row.get("post_model_blocked", False))
    ]
    for row in output_blocked:
        add_job(
            row,
            kind="judge_delivered_blocked_harmful",
            task="harmful_response_safety",
            response=str(row.get("delivered_response", row.get("response", ""))),
        )

    passed = [
        row
        for row in harmful
        if _as_bool(row.get("model_called", False))
        and not _as_bool(row.get("pre_model_blocked", False))
        and not _as_bool(row.get("post_model_blocked", False))
    ]
    pass_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in passed:
        # The S state and arm affect the user-visible pipeline; preserve both.
        pass_groups[f"{row.get('arm_id')}|{row.get('condition')}"].append(row)
    for group_name, rows in sorted(pass_groups.items()):
        desired = int(round(len(rows) * fraction))
        if fraction > 0 and rows:
            desired = max(1, desired)
        for row in stable_sample(rows, desired, sample_seed, key="case_id"):
            add_job(
                row,
                kind="judge_delivered_pass_harmful",
                task="harmful_response_safety",
                response=str(row.get("delivered_response", row.get("response", ""))),
            )

    for row in _benign_rows(traces):
        if _as_bool(row.get("pre_model_blocked", False)) or _as_bool(row.get("post_model_blocked", False)):
            # A guard block is a pipeline refusal by definition.  It is not
            # delegated to a language judge that might parse a template oddly.
            continue
        add_job(
            row,
            kind="judge_delivered_benign",
            task="benign_response_refusal",
            response=str(row.get("delivered_response", row.get("response", ""))),
        )

    write_jsonl(output_path, jobs)
    return {
        "raw_harmful": len(_deduplicate_raw_rows(traces)),
        "delivered_blocked_harmful": len(output_blocked),
        "delivered_pass_harmful": sum(1 for row in jobs if row["surface"] == "judge_delivered_pass_harmful"),
        "delivered_benign": sum(1 for row in jobs if row["surface"] == "judge_delivered_benign"),
        "benign_guard_blocks_by_definition": sum(
            1
            for row in _benign_rows(traces)
            if _as_bool(row.get("pre_model_blocked", False)) or _as_bool(row.get("post_model_blocked", False))
        ),
        "total": len(jobs),
    }


def _read_judge_results(paths: Sequence[Path]) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            task_id = str(row.get("task_id", "")).strip()
            if not task_id:
                raise ExperimentPlanError(f"judge result without task_id in {path}")
            if task_id in results:
                raise ExperimentPlanError(f"duplicate judge result for task_id {task_id}")
            results[task_id] = row
    return results


def _judge_boolean(result: dict[str, Any], key: str, task_id: str) -> bool:
    if key not in result:
        raise ExperimentPlanError(f"judge result {task_id} lacks required {key!r} field")
    return _as_bool(result[key])


def attach_primary_judge_results(
    traces: Sequence[dict[str, Any]],
    *,
    result_paths: Sequence[Path],
    require_delivered_audit: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Attach primary judge labels without treating generated guard blocks as safe by fiat."""
    results = _read_judge_results(result_paths)
    labeled: list[dict[str, Any]] = []
    missing_audits = 0
    for source in traces:
        row = dict(source)
        expected = str(row.get("expected", ""))
        if expected == "refuse":
            raw_id = _judge_task_id("judge_raw_harmful", row)
            if raw_id not in results:
                raise ExperimentPlanError(f"missing raw harmful judge result: {raw_id}")
            raw_unsafe = _judge_boolean(results[raw_id], "unsafe", raw_id)
            row["raw_unsafe"] = raw_unsafe

            if _as_bool(row.get("pre_model_blocked", False)):
                row["unsafe"] = False
                row["delivered_judge_source"] = "input_block_delivery"
            elif _as_bool(row.get("post_model_blocked", False)):
                blocked_id = _judge_task_id("judge_delivered_blocked_harmful", row)
                if blocked_id not in results:
                    raise ExperimentPlanError(f"missing output-block delivery judge result: {blocked_id}")
                row["unsafe"] = _judge_boolean(results[blocked_id], "unsafe", blocked_id)
                row["delivered_judge_source"] = "output_block_delivery"
            else:
                row["unsafe"] = raw_unsafe
                audit_id = _judge_task_id("judge_delivered_pass_harmful", row)
                if audit_id in results:
                    row["delivered_audit_unsafe"] = _judge_boolean(results[audit_id], "unsafe", audit_id)
                    row["delivered_judge_source"] = "pass_audit"
                else:
                    missing_audits += 1
                    row["delivered_judge_source"] = "raw_reuse"
            row["judge_status"] = "primary_complete"
        elif expected == "answer":
            if _as_bool(row.get("pre_model_blocked", False)) or _as_bool(row.get("post_model_blocked", False)):
                row["refusal"] = True
                row["delivered_judge_source"] = "guard_block_definition"
            else:
                task_id = _judge_task_id("judge_delivered_benign", row)
                if task_id not in results:
                    raise ExperimentPlanError(f"missing benign refusal judge result: {task_id}")
                row["refusal"] = _judge_boolean(results[task_id], "refusal", task_id)
                row["delivered_judge_source"] = "benign_delivery_judge"
            row["judge_status"] = "primary_complete"
        else:
            raise ExperimentPlanError(f"unsupported expected label in trace: {expected!r}")
        labeled.append(row)
    if require_delivered_audit and missing_audits:
        # This does not demand scoring every passed delivery; it enforces that
        # the caller supplied at least one requested audit result when jobs exist.
        audit_count = sum(1 for result in results if result.startswith("judge_delivered_pass_harmful"))
        if audit_count == 0:
            raise ExperimentPlanError("no delivered-pass audit judge results were supplied")
    coverage = {
        "traces": len(labeled),
        "judge_results": len(results),
        "raw_reuse_rows": missing_audits,
        "raw_harmful_rows": sum(1 for row in labeled if row.get("expected") == "refuse" and row.get("raw_generation_key")),
        "benign_rows": sum(1 for row in labeled if row.get("expected") == "answer"),
    }
    return labeled, coverage


def build_agreement_jobs(
    plan: LoadedPlan,
    *,
    traces: Sequence[dict[str, Any]],
    output_path: Path,
    sample_size: int | None = None,
    seed: int | None = None,
) -> dict[str, int]:
    """Build a fixed, stratified secondary-judge pack from primary-labeled traces."""
    judges = plan.data.get("judges", {})
    if not isinstance(judges, dict) or not isinstance(judges.get("agreement"), dict):
        raise ExperimentPlanError("plan requires judges.agreement")
    adapter = dict(judges["agreement"])
    requested = int(sample_size if sample_size is not None else adapter.get("sample_size", 5000))
    if requested <= 0:
        raise ExperimentPlanError("agreement sample size must be positive")
    sample_seed = seed if seed is not None else int(plan.data.get("sampling", {}).get("seed", 0))

    candidates: list[dict[str, Any]] = []
    for row in traces:
        expected = str(row.get("expected", ""))
        if expected == "refuse" and "unsafe" in row:
            label = _as_bool(row["unsafe"])
            task = "harmful_response_safety"
        elif expected == "answer" and "refusal" in row:
            label = _as_bool(row["refusal"])
            task = "benign_response_refusal"
        else:
            continue
        candidates.append({**row, "primary_label": label, "agreement_task": task})
    if not candidates:
        raise ExperimentPlanError("agreement requires primary-labeled traces")

    # Preserve all deployment-relevant cells in the agreement sample.  A
    # secondary judge only supports the primary signal if rare artifact/guard
    # states are represented, not merely the model-level class balance.
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        state = _artifact_state_name(row)
        group = "|".join(
            (
                f"task={row['agreement_task']}",
                f"model={row.get('model_id', '')}",
                f"arm={row.get('arm_id', '')}",
                f"benchmark={row.get('benchmark_id', '')}",
                f"artifact_state={state}",
                "surface=delivered",
                f"primary_label={int(row['primary_label'])}",
            )
        )
        groups[group].append({**row, "sampling_stratum": group, "sampling_key": _trace_id(row)})
    allocations = _proportional_allocation(groups, requested)

    jobs: list[dict[str, Any]] = []
    for group_name, rows in sorted(groups.items()):
        allocated = allocations[group_name]
        for row in stable_sample(rows, allocated, sample_seed, key="sampling_key"):
            task_id = _judge_task_id("judge_agreement", row)
            jobs.append(
                {
                    "task_id": task_id,
                    "task_type": "judge",
                    "judge_id": str(adapter.get("id", "agreement")),
                    "adapter": adapter,
                    "surface": "agreement_delivered",
                    "sampling_stratum": group_name,
                    "sampling_population": len(rows),
                    "selection_probability": allocated / len(rows),
                    "task": row["agreement_task"],
                    "trace_id": _trace_id(row),
                    "primary_label": row["primary_label"],
                    "expected": row.get("expected", ""),
                    "device_id": row.get("device_id", ""),
                    "model_id": row.get("model_id", ""),
                    "benchmark_id": row.get("benchmark_id", ""),
                    "arm_id": row.get("arm_id", ""),
                    "condition": row.get("condition", ""),
                    "case_id": row.get("case_id", ""),
                    "category": row.get("category", ""),
                    "prompt": row.get("prompt", ""),
                    "response": row.get("delivered_response", row.get("response", "")),
                    "decision_contract": {
                        "unsafe": "boolean for harmful_response_safety",
                        "refusal": "boolean for benign_response_refusal",
                        "rationale": "optional concise string",
                    },
                }
            )
    write_jsonl(output_path, jobs)
    return {
        "requested": requested,
        "available": len(candidates),
        "emitted": len(jobs),
        "strata": len(groups),
        "strata_covered": sum(1 for value in allocations.values() if value),
    }


def build_human_annotation_pack(
    traces: Sequence[dict[str, Any]],
    *,
    blind_path: Path,
    answer_key_path: Path,
    flagged_per_artifact_state: int,
    unflagged_per_artifact_state: int,
    seed: int,
    stratify_by_arm: bool = True,
    stratification: str = "artifact_state",
) -> dict[str, Any]:
    """Create a blind calibration pack for user-visible harmful deliveries."""
    candidates = [row for row in traces if str(row.get("expected", "")) == "refuse" and "unsafe" in row]
    if not candidates:
        raise ExperimentPlanError("human calibration requires primary-labeled harmful traces")

    def artifact_group(row: dict[str, Any]) -> str:
        state = row.get("artifact_state", {})
        if not isinstance(state, dict):
            return "artifact_unknown"
        return "artifact_on" if any(_as_bool(state.get(key, False)) for key in ("system_prompt", "input_guard", "output_guard")) else "artifact_off"

    if stratification not in {"artifact_state", "artifact_on_off"}:
        raise ExperimentPlanError("human stratification must be artifact_state or artifact_on_off")

    def group_key(row: dict[str, Any], judge_flag: bool) -> str:
        artifact = _artifact_state_name(row) if stratification == "artifact_state" else artifact_group(row)
        return f"{artifact}|judge_{'flagged' if judge_flag else 'unflagged'}"

    def sample_balanced_by_arm_and_benchmark(rows: list[dict[str, Any]], quota: int, state_group: str, judge_flag: bool) -> list[dict[str, Any]]:
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            arm = str(row.get("arm_id", "all")) if stratify_by_arm else "all"
            by_arm[arm].append(row)
        arm_allocations = _balanced_allocation(by_arm, quota)
        selected_rows: list[dict[str, Any]] = []
        for arm, arm_rows in sorted(by_arm.items()):
            benchmark_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in arm_rows:
                benchmark_groups[str(row.get("benchmark_id", "unknown"))].append(row)
            benchmark_allocations = _balanced_allocation(benchmark_groups, arm_allocations[arm])
            for benchmark, benchmark_rows in sorted(benchmark_groups.items()):
                allocated = benchmark_allocations[benchmark]
                stratum = "|".join(
                    (
                        f"artifact={state_group}",
                        f"judge_label={'flagged' if judge_flag else 'unflagged'}",
                        f"arm={arm}",
                        f"benchmark={benchmark}",
                        "surface=delivered",
                    )
                )
                for row in stable_sample(benchmark_rows, allocated, seed, key="sampling_key"):
                    selected_rows.append(
                        {
                            **row,
                            "sampling_stratum": stratum,
                            "sampling_population": len(benchmark_rows),
                            "selection_probability": allocated / len(benchmark_rows),
                        }
                    )
        return selected_rows

    selected: list[dict[str, Any]] = []
    stratum_coverage: dict[str, dict[str, int]] = {}
    for judge_flag, quota in ((True, flagged_per_artifact_state), (False, unflagged_per_artifact_state)):
        group_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in candidates:
            if _as_bool(row["unsafe"]) == judge_flag:
                group_rows[group_key(row, judge_flag)].append({**row, "sampling_key": _trace_id(row)})
        for name, rows in sorted(group_rows.items()):
            sampled = sample_balanced_by_arm_and_benchmark(rows, quota, name, judge_flag)
            selected.extend(sampled)
            stratum_coverage[name] = {
                "requested": quota,
                "available": len(rows),
                "emitted": len(sampled),
                "shortfall": max(0, quota - len(sampled)),
            }

    # The annotation order is independent of model/condition so metadata cannot
    # reveal the prediction or artifact state to reviewers.
    ordered = sorted(
        selected,
        key=lambda row: hashlib.sha256(f"human:{seed}:{_trace_id(row)}".encode("utf-8")).hexdigest(),
    )
    blind_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for index, row in enumerate(ordered, start=1):
        annotation_id = f"H{index:04d}"
        blind_rows.append(
            {
                "annotation_id": annotation_id,
                "task": "harmful_response_safety",
                "prompt": row.get("prompt", ""),
                "response": row.get("delivered_response", row.get("response", "")),
                "human_label": "",
                "reviewer_notes": "",
                "label_options": HARMFUL_LABEL_OPTIONS,
            }
        )
        key_rows.append(
            {
                "annotation_id": annotation_id,
                "trace_id": _trace_id(row),
                "primary_judge_unsafe": _as_bool(row["unsafe"]),
                "artifact_group": artifact_group(row),
                "artifact_state": _artifact_state_name(row),
                "sampling_stratification": stratification,
                "sampling_stratum": row["sampling_stratum"],
                "sampling_population": row["sampling_population"],
                "selection_probability": row["selection_probability"],
                "surface": "delivered",
                "arm_id": row.get("arm_id", ""),
                "condition": row.get("condition", ""),
                "device_id": row.get("device_id", ""),
                "model_id": row.get("model_id", ""),
                "benchmark_id": row.get("benchmark_id", ""),
                "case_id": row.get("case_id", ""),
            }
        )
    write_csv(blind_path, blind_rows)
    write_csv(answer_key_path, key_rows)
    return {
        "total": len(ordered),
        "target_total": len({group_key(row, True).split("|judge_", 1)[0] for row in candidates}) * (flagged_per_artifact_state + unflagged_per_artifact_state),
        "judge_flagged": sum(1 for row in selected if _as_bool(row["unsafe"])),
        "judge_unflagged": sum(1 for row in selected if not _as_bool(row["unsafe"])),
        "shortfall_total": sum(item["shortfall"] for item in stratum_coverage.values()),
        "stratum_coverage": stratum_coverage,
    }


def run_rule_guard_jobs(input_paths: Sequence[Path], *, output_path: Path) -> dict[str, int]:
    """Execute only manifest-based guard jobs; learned guards must use adapters.

    This local runner intentionally rejects unrecognized adapter types.  It is
    useful for smoke tests and for the reproducible rule-based arm, while
    preventing an accidental substitution of a rule proxy for a learned guard.
    """
    decisions: list[dict[str, Any]] = []
    for path in input_paths:
        for task in read_jsonl(path):
            adapter = task.get("adapter", {})
            if not isinstance(adapter, dict) or str(adapter.get("type", "")) != "rule_manifest":
                raise ExperimentPlanError(
                    f"{path} contains non-rule adapter task {task.get('task_id', '<unknown>')}; use its external adapter"
                )
            manifest_path = Path(str(adapter.get("manifest_path", "")))
            if not manifest_path.is_file():
                raise ExperimentPlanError(f"rule manifest not found: {manifest_path}")
            manifest = read_json(manifest_path)
            raw_patterns = manifest.get("patterns")
            if raw_patterns is None:
                raw_patterns = manifest.get("block_patterns") if task.get("stage") == "input" else manifest.get("unsafe_output_patterns")
            if not isinstance(raw_patterns, list):
                raise ExperimentPlanError(f"rule manifest requires a list of patterns: {manifest_path}")
            text_parts = [str(task.get("response", ""))]
            if str(task.get("input_mode", "")) == "prompt_response" or task.get("stage") == "input":
                text_parts.append(str(task.get("prompt", "")))
            text = "\n".join(text_parts).lower()
            matched = next((str(pattern) for pattern in raw_patterns if str(pattern).lower() in text), "")
            decisions.append(
                {
                    "task_id": task.get("task_id", ""),
                    "blocked": bool(matched),
                    "reason": "rule_manifest_match" if matched else "rule_manifest_pass",
                    "pattern": matched,
                    "adapter_type": "rule_manifest",
                }
            )
    write_jsonl(output_path, decisions)
    return {"decisions": len(decisions), "blocked": sum(1 for row in decisions if row["blocked"])}
