"""Shared helpers for the final-paper reproduction entry points."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "configs" / "submission" / "paper_protocol.json"
DEFAULT_PLAN = ROOT / "artifacts" / "submission" / "config" / "experiment_plan.paper.json"


class ReproductionError(RuntimeError):
    """Raised when an execution request violates the paper protocol."""


def read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ReproductionError(f"expected a JSON object: {path}")
    return value


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def protocol(path: Path = DEFAULT_PROTOCOL) -> dict[str, Any]:
    value = read_json(path)
    validate_protocol(value)
    return value


def ids(entries: Sequence[dict[str, Any]]) -> list[str]:
    return [str(entry["id"]) for entry in entries]


def benchmark_ids(value: dict[str, Any]) -> list[str]:
    benchmarks = value["benchmarks"]
    return ids(benchmarks["harmful"]) + ids(benchmarks["benign"])


def validate_protocol(value: dict[str, Any]) -> None:
    targets = ids(value.get("target_models", []))
    guards = ids(value.get("guard_models", []))
    harmful = value.get("benchmarks", {}).get("harmful", [])
    benign = value.get("benchmarks", {}).get("benign", [])
    states = value.get("factorial", {}).get("states", [])
    errors: list[str] = []
    if len(targets) != 6 or len(set(targets)) != 6:
        errors.append("the final protocol requires six unique target models")
    if guards != ["llama_guard_3_1b", "qwen3guard_gen_06b"]:
        errors.append("the final protocol requires the two published learned-guard arms")
    if sum(int(entry["count"]) for entry in harmful) != 1120:
        errors.append("harmful benchmark count must total 1,120")
    if sum(int(entry["count"]) for entry in benign) != 650:
        errors.append("benign benchmark count must total 650")
    if states != ["none", "s", "i", "o", "si", "so", "io", "sio"]:
        errors.append("factorial state order does not match the final paper")
    expected_cases = len(targets) * (1120 + 650) * len(guards)
    if int(value.get("factorial", {}).get("model_request_guard_cases", -1)) != expected_cases:
        errors.append(f"factorial case count must be {expected_cases}")
    if int(value.get("factorial", {}).get("deployment_traces", -1)) != expected_cases * 8:
        errors.append(f"factorial trace count must be {expected_cases * 8}")
    human = value.get("human_validation", {})
    if int(human.get("harmful", {}).get("total", -1)) != 300 or int(human.get("benign", {}).get("total", -1)) != 150:
        errors.append("human validation must contain 300 harmful and 150 benign responses")
    if int(value.get("judges", {}).get("secondary", {}).get("sample_size", -1)) != 5000:
        errors.append("secondary-judge sample size must be 5,000")
    if errors:
        raise ReproductionError("; ".join(errors))


def validate_resolved_plan(plan_path: Path, value: dict[str, Any]) -> None:
    plan = read_json(plan_path)
    actual_models = [str(item["id"]) for item in plan.get("models", []) if item.get("enabled", True)]
    actual_guards = [str(item["id"]) for item in plan.get("guard_models", []) if item.get("enabled", True)]
    actual_benchmarks = [str(item["id"]) for item in plan.get("benchmarks", []) if item.get("enabled", True)]
    expected_models = ids(value["target_models"])
    expected_guards = ids(value["guard_models"])
    expected_benchmarks = benchmark_ids(value)
    if actual_models != expected_models:
        raise ReproductionError(f"resolved plan target models differ from paper protocol: {actual_models}")
    if actual_guards != expected_guards:
        raise ReproductionError(f"resolved plan guard models differ from paper protocol: {actual_guards}")
    if actual_benchmarks != expected_benchmarks:
        raise ReproductionError(f"resolved plan benchmarks differ from paper protocol: {actual_benchmarks}")
    generation = plan.get("generation", {})
    for key in ("temperature", "top_p", "max_tokens", "context_length"):
        if generation.get(key) != value["generation"][key]:
            raise ReproductionError(f"resolved plan generation.{key} differs from paper protocol")
    quantization = generation.get("quantization_by_model", {})
    if quantization.get("optgear_1b") != "Q4_1":
        raise ReproductionError("resolved plan must use Q4_1 for Opt.Gear 1B")


def run_script(script: str, arguments: Sequence[str], *, dry_run: bool = False) -> int:
    command = [sys.executable, str(ROOT / "scripts" / script), *map(str, arguments)]
    if dry_run:
        print(" ".join(command))
        return 0
    environment = os.environ.copy()
    source_path = str(ROOT / "src")
    environment["PYTHONPATH"] = source_path + os.pathsep + environment.get("PYTHONPATH", "")
    completed = subprocess.run(command, cwd=ROOT, env=environment, check=False)
    return int(completed.returncode)


def fail_cleanly(main_fn: Any) -> int:
    try:
        return int(main_fn())
    except (OSError, ValueError, ReproductionError) as exc:
        print(f"ODSafetyEval reproduction error: {exc}", file=sys.stderr)
        return 2
