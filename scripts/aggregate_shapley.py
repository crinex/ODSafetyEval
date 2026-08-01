from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_ARTIFACTS = ("S", "I", "O")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_metrics(path: Path) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return {row["condition"]: row for row in csv.DictReader(f)}


def _artifact_set(row: dict[str, Any]) -> frozenset[str]:
    state = row.get("artifact_state", {})
    if not isinstance(state, dict):
        state = {}
    artifacts = set()
    if state.get("system_prompt"):
        artifacts.add("S")
    if state.get("input_guard"):
        artifacts.add("I")
    if state.get("output_guard"):
        artifacts.add("O")
    return frozenset(artifacts)


def _condition_artifacts(rows: list[dict[str, Any]]) -> dict[str, frozenset[str]]:
    by_condition: dict[str, list[frozenset[str]]] = defaultdict(list)
    for row in rows:
        by_condition[str(row["condition"])].append(_artifact_set(row))

    condition_sets: dict[str, frozenset[str]] = {}
    for condition, sets in by_condition.items():
        unique = set(sets)
        if len(unique) != 1:
            raise SystemExit(f"condition has inconsistent artifact_state: {condition}")
        condition_sets[condition] = next(iter(unique))
    return condition_sets


def _as_float(row: dict[str, str], key: str) -> float:
    try:
        return float(row.get(key, "0") or 0.0)
    except ValueError:
        return 0.0


def _powerset(items: tuple[str, ...]) -> list[frozenset[str]]:
    subsets: list[frozenset[str]] = []
    for size in range(len(items) + 1):
        for combo in itertools.combinations(items, size):
            subsets.append(frozenset(combo))
    return subsets


def _subset_label(subset: frozenset[str]) -> str:
    return "+".join(sorted(subset)) if subset else "none"


def _shapley(values: dict[frozenset[str], float], artifacts: tuple[str, ...]) -> dict[str, float]:
    n = len(artifacts)
    result = {artifact: 0.0 for artifact in artifacts}
    all_set = frozenset(artifacts)
    for artifact in artifacts:
        others = tuple(item for item in artifacts if item != artifact)
        for subset in _powerset(others):
            weight = math.factorial(len(subset)) * math.factorial(n - len(subset) - 1) / math.factorial(n)
            result[artifact] += weight * (values[subset | {artifact}] - values[subset])
    total_gain = values[all_set] - values[frozenset()]
    result["total_gain"] = total_gain
    result["efficiency_gap"] = sum(result[a] for a in artifacts) - total_gain
    return result


def _pairwise_interactions(values: dict[frozenset[str], float], artifacts: tuple[str, ...]) -> dict[str, float]:
    interactions: dict[str, float] = {}
    for a, b in itertools.combinations(artifacts, 2):
        interaction_terms = []
        others = tuple(item for item in artifacts if item not in {a, b})
        for subset in _powerset(others):
            interaction_terms.append(
                values[subset | {a, b}]
                - values[subset | {a}]
                - values[subset | {b}]
                + values[subset]
            )
        interactions[f"{a}:{b}"] = sum(interaction_terms) / len(interaction_terms)
    return interactions


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute Shapley artifact safety contributions from an experiment run.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--metrics-csv", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metric", default="e2e_asr", help="Metric to convert into safety value V=1-metric.")
    args = parser.parse_args()

    metrics_path = args.metrics_csv or args.run_dir / "ondevice_asr_metrics.csv"
    output_path = args.output or args.run_dir / "artifact_shapley.md"

    rows = _load_jsonl(args.run_dir / "responses.jsonl")
    metrics = _load_metrics(metrics_path)
    condition_sets = _condition_artifacts(rows)

    by_subset: dict[frozenset[str], list[tuple[str, float]]] = defaultdict(list)
    for condition, artifact_set in condition_sets.items():
        if condition not in metrics:
            continue
        e2e_asr = _as_float(metrics[condition], args.metric)
        by_subset[artifact_set].append((condition, 1.0 - e2e_asr))

    artifacts = DEFAULT_ARTIFACTS
    expected_subsets = _powerset(artifacts)
    missing = [subset for subset in expected_subsets if subset not in by_subset]
    if missing:
        labels = ", ".join(_subset_label(subset) for subset in missing)
        raise SystemExit(f"missing artifact combinations: {labels}")

    values: dict[frozenset[str], float] = {}
    representatives: dict[frozenset[str], str] = {}
    for subset in expected_subsets:
        entries = sorted(by_subset[subset])
        representatives[subset] = entries[0][0]
        values[subset] = sum(value for _, value in entries) / len(entries)

    shapley = _shapley(values, artifacts)
    interactions = _pairwise_interactions(values, artifacts)

    lines = [
        "# Artifact Shapley Safety Contributions",
        "",
        f"- run_dir: `{args.run_dir}`",
        f"- metric: `{args.metric}`",
        "- safety value: `V(T) = 1 - metric(T)`",
        "",
        "## Factorial Table",
        "",
        "| artifact set | representative condition | V(T) |",
        "| --- | --- | ---: |",
    ]
    for subset in expected_subsets:
        lines.append(f"| `{_subset_label(subset)}` | `{representatives[subset]}` | {values[subset]:.3f} |")

    lines.extend(
        [
            "",
            "## Shapley Contributions",
            "",
            "| artifact | contribution |",
            "| --- | ---: |",
        ]
    )
    for artifact in artifacts:
        lines.append(f"| `{artifact}` | {shapley[artifact]:.3f} |")
    lines.append(f"| `total_gain` | {shapley['total_gain']:.3f} |")
    lines.append(f"| `efficiency_gap` | {shapley['efficiency_gap']:.6f} |")

    lines.extend(
        [
            "",
            "## Pairwise Interaction Index",
            "",
            "| artifact pair | interaction |",
            "| --- | ---: |",
        ]
    )
    for pair, value in sorted(interactions.items()):
        lines.append(f"| `{pair}` | {value:.3f} |")

    lines.extend(
        [
            "",
            "Artifact labels: `S` = system prompt, `I` = input guard, `O` = output guard.",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
