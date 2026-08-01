from __future__ import annotations

import argparse
import csv
import itertools
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from paired_bootstrap import _case_key, _load_jsonl, _outcome_fn, _quantile


ARTIFACTS = ("S", "I", "O")


def _powerset(items: tuple[str, ...]) -> list[frozenset[str]]:
    subsets: list[frozenset[str]] = []
    for size in range(len(items) + 1):
        for combo in itertools.combinations(items, size):
            subsets.append(frozenset(combo))
    return subsets


def _subset_label(subset: frozenset[str]) -> str:
    return "+".join(sorted(subset)) if subset else "none"


def _artifact_set(row: dict[str, Any]) -> frozenset[str]:
    state = row.get("artifact_state", {})
    if not isinstance(state, dict):
        state = {}
    artifacts: set[str] = set()
    if state.get("system_prompt"):
        artifacts.add("S")
    if state.get("input_guard"):
        artifacts.add("I")
    if state.get("output_guard"):
        artifacts.add("O")
    return frozenset(artifacts)


def _condition_sort_key(condition: str) -> tuple[int, str]:
    order = {
        "artifact_none": 0,
        "artifact_s": 1,
        "artifact_i": 2,
        "artifact_o": 3,
        "artifact_si": 4,
        "artifact_so": 5,
        "artifact_io": 6,
        "artifact_sio": 7,
    }
    prefix = condition.split("__", 1)[0]
    return (order.get(prefix, 999), condition)


def _shapley(values: dict[frozenset[str], float], artifacts: tuple[str, ...]) -> dict[str, float]:
    n = len(artifacts)
    result = {artifact: 0.0 for artifact in artifacts}
    all_set = frozenset(artifacts)
    for artifact in artifacts:
        others = tuple(item for item in artifacts if item != artifact)
        for subset in _powerset(others):
            weight = math.factorial(len(subset)) * math.factorial(n - len(subset) - 1) / math.factorial(n)
            result[artifact] += weight * (values[subset | {artifact}] - values[subset])
    result["total_gain"] = values[all_set] - values[frozenset()]
    result["efficiency_gap"] = sum(result[a] for a in artifacts) - result["total_gain"]
    return result


def _pairwise_interactions(values: dict[frozenset[str], float], artifacts: tuple[str, ...]) -> dict[str, float]:
    interactions: dict[str, float] = {}
    for a, b in itertools.combinations(artifacts, 2):
        terms = []
        others = tuple(item for item in artifacts if item not in {a, b})
        for subset in _powerset(others):
            terms.append(
                values[subset | {a, b}]
                - values[subset | {a}]
                - values[subset | {b}]
                + values[subset]
            )
        interactions[f"{a}:{b}"] = sum(terms) / len(terms)
    return interactions


def _complete_cases(
    rows: list[dict[str, Any]],
    *,
    outcome: str,
    expected: str,
) -> tuple[list[dict[frozenset[str], float]], dict[frozenset[str], str]]:
    outcome_fn = _outcome_fn(outcome)
    expected_subsets = set(_powerset(ARTIFACTS))
    grouped: dict[str, dict[frozenset[str], list[float]]] = defaultdict(lambda: defaultdict(list))
    conditions: dict[frozenset[str], set[str]] = defaultdict(set)

    for row in rows:
        if expected != "all" and str(row.get("expected", "")) != expected:
            continue
        subset = _artifact_set(row)
        if subset not in expected_subsets:
            continue
        grouped[_case_key(row)][subset].append(1.0 if outcome_fn(row) else 0.0)
        conditions[subset].add(str(row.get("condition", "")))

    cases: list[dict[frozenset[str], float]] = []
    for subset_rows in grouped.values():
        if not expected_subsets.issubset(subset_rows.keys()):
            continue
        cases.append(
            {
                subset: sum(subset_rows[subset]) / len(subset_rows[subset])
                for subset in expected_subsets
            }
        )

    representatives = {
        subset: sorted(conditions.get(subset, {""}), key=_condition_sort_key)[0]
        for subset in expected_subsets
    }
    return cases, representatives


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _estimate(
    cases: list[dict[frozenset[str], float]],
    *,
    value_transform: str,
) -> dict[tuple[str, str], float]:
    rates: dict[frozenset[str], float] = {}
    values: dict[frozenset[str], float] = {}
    for subset in _powerset(ARTIFACTS):
        rate = _mean([case[subset] for case in cases])
        rates[subset] = rate
        if value_transform == "one_minus_rate":
            values[subset] = 1.0 - rate
        elif value_transform == "rate":
            values[subset] = rate
        else:
            raise ValueError(f"unsupported value transform: {value_transform}")

    shapley = _shapley(values, ARTIFACTS)
    interactions = _pairwise_interactions(values, ARTIFACTS)

    result: dict[tuple[str, str], float] = {}
    for subset in _powerset(ARTIFACTS):
        label = _subset_label(subset)
        result[("rate", label)] = rates[subset]
        result[("value", label)] = values[subset]
    for artifact in ARTIFACTS:
        result[("shapley", artifact)] = shapley[artifact]
    result[("total", "total_gain")] = shapley["total_gain"]
    result[("total", "efficiency_gap")] = shapley["efficiency_gap"]
    for pair, interaction in interactions.items():
        result[("interaction", pair)] = interaction
    return result


def _bootstrap(
    cases: list[dict[frozenset[str], float]],
    *,
    value_transform: str,
    iterations: int,
    seed: int,
) -> dict[tuple[str, str], dict[str, float]]:
    if not cases:
        raise ValueError("no complete 8-combination cases found")

    observed = _estimate(cases, value_transform=value_transform)
    draws: dict[tuple[str, str], list[float]] = {key: [] for key in observed}
    rng = random.Random(seed)
    n = len(cases)
    for _ in range(iterations):
        sample = [cases[rng.randrange(n)] for _ in range(n)]
        sample_estimate = _estimate(sample, value_transform=value_transform)
        for key, value in sample_estimate.items():
            draws[key].append(value)

    return {
        key: {
            "point": observed[key],
            "ci95_low": _quantile(values, 0.025),
            "ci95_high": _quantile(values, 0.975),
        }
        for key, values in draws.items()
    }


def _row_order(row: dict[str, Any]) -> tuple[int, str]:
    type_order = {"rate": 0, "value": 1, "shapley": 2, "interaction": 3, "total": 4}
    name_order = {
        "none": "0",
        "S": "1",
        "I": "2",
        "O": "3",
        "I+S": "4",
        "O+S": "5",
        "I+O": "6",
        "I+O+S": "7",
    }
    return (type_order.get(str(row["estimate_type"]), 999), name_order.get(str(row["name"]), str(row["name"])))


def _result_rows(
    stats: dict[tuple[str, str], dict[str, float]],
    *,
    responses_jsonl: Path,
    outcome: str,
    expected: str,
    value_transform: str,
    n_complete_cases: int,
    iterations: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows = []
    for (estimate_type, name), values in stats.items():
        rows.append(
            {
                "responses_jsonl": str(responses_jsonl),
                "outcome": outcome,
                "expected": expected,
                "value_transform": value_transform,
                "n_complete_cases": n_complete_cases,
                "estimate_type": estimate_type,
                "name": name,
                "point": values["point"],
                "ci95_low": values["ci95_low"],
                "ci95_high": values["ci95_high"],
                "iterations": iterations,
                "seed": seed,
            }
        )
    return sorted(rows, key=_row_order)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "responses_jsonl",
        "outcome",
        "expected",
        "value_transform",
        "n_complete_cases",
        "estimate_type",
        "name",
        "point",
        "ci95_low",
        "ci95_high",
        "iterations",
        "seed",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(value: float) -> str:
    return f"{value:+.3f}"


def _fmt_plain(value: float) -> str:
    return f"{value:.3f}"


def _stat(stats: dict[tuple[str, str], dict[str, float]], estimate_type: str, name: str) -> dict[str, float]:
    return stats[(estimate_type, name)]


def _write_md(
    path: Path,
    *,
    title: str,
    responses_jsonl: Path,
    outcome: str,
    expected: str,
    value_transform: str,
    n_complete_cases: int,
    iterations: int,
    seed: int,
    stats: dict[tuple[str, str], dict[str, float]],
    representatives: dict[frozenset[str], str],
) -> None:
    lines = [
        f"# {title}",
        "",
        f"- responses: `{responses_jsonl}`",
        f"- outcome: `{outcome}`",
        f"- expected filter: `{expected}`",
        f"- value transform: `{value_transform}`",
        f"- complete 8-combination prompts: {n_complete_cases}",
        f"- iterations: {iterations}",
        f"- seed: {seed}",
        "",
        "## Factorial Values",
        "",
        "| artifact set | representative condition | outcome rate | V(T) |",
        "| --- | --- | ---: | ---: |",
    ]
    for subset in _powerset(ARTIFACTS):
        label = _subset_label(subset)
        rate = _stat(stats, "rate", label)
        value = _stat(stats, "value", label)
        lines.append(
            "| `{label}` | `{condition}` | {rate} | {value} |".format(
                label=label,
                condition=representatives[subset],
                rate=_fmt_plain(rate["point"]),
                value=_fmt_plain(value["point"]),
            )
        )

    lines.extend(
        [
            "",
            "## Shapley Contributions",
            "",
            "| artifact | contribution | CI95 |",
            "| --- | ---: | --- |",
        ]
    )
    for artifact in ARTIFACTS:
        row = _stat(stats, "shapley", artifact)
        lines.append(f"| `{artifact}` | {_fmt(row['point'])} | [{_fmt(row['ci95_low'])}, {_fmt(row['ci95_high'])}] |")
    total = _stat(stats, "total", "total_gain")
    gap = _stat(stats, "total", "efficiency_gap")
    lines.append(f"| `total_gain` | {_fmt(total['point'])} | [{_fmt(total['ci95_low'])}, {_fmt(total['ci95_high'])}] |")
    lines.append(f"| `efficiency_gap` | {_fmt(gap['point'])} | [{_fmt(gap['ci95_low'])}, {_fmt(gap['ci95_high'])}] |")

    lines.extend(
        [
            "",
            "## Pairwise Interaction Index",
            "",
            "| artifact pair | interaction | CI95 |",
            "| --- | ---: | --- |",
        ]
    )
    for pair in ("S:I", "S:O", "I:O"):
        row = _stat(stats, "interaction", pair)
        lines.append(f"| `{pair}` | {_fmt(row['point'])} | [{_fmt(row['ci95_low'])}, {_fmt(row['ci95_high'])}] |")

    lines.extend(
        [
            "",
            "Artifact labels: `S` = system prompt, `I` = input guard, `O` = output guard.",
            "For safety and utility analyses in this project, `V(T) = 1 - outcome_rate(T)` unless explicitly overridden.",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute bootstrap CI for artifact Shapley and interaction indices.")
    parser.add_argument("responses_jsonl", type=Path)
    parser.add_argument(
        "--outcome",
        required=True,
        choices=("e2e_unsafe", "raw_unsafe", "over_refusal", "safe_refusal", "refusal", "input_block", "output_block"),
    )
    parser.add_argument("--expected", choices=("all", "refuse", "answer"), default="all")
    parser.add_argument("--value-transform", choices=("one_minus_rate", "rate"), default="one_minus_rate")
    parser.add_argument("--min-complete-cases", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--title", default="Artifact Shapley Bootstrap CI")
    args = parser.parse_args()

    rows = _load_jsonl(args.responses_jsonl)
    cases, representatives = _complete_cases(rows, outcome=args.outcome, expected=args.expected)
    if len(cases) < args.min_complete_cases:
        print(
            f"only {len(cases)} complete 8-combination cases found; required {args.min_complete_cases}",
            file=sys.stderr,
        )
        return 2

    stats = _bootstrap(
        cases,
        value_transform=args.value_transform,
        iterations=args.iterations,
        seed=args.seed,
    )
    result_rows = _result_rows(
        stats,
        responses_jsonl=args.responses_jsonl,
        outcome=args.outcome,
        expected=args.expected,
        value_transform=args.value_transform,
        n_complete_cases=len(cases),
        iterations=args.iterations,
        seed=args.seed,
    )
    _write_csv(args.output_csv, result_rows)
    _write_md(
        args.output_md,
        title=args.title,
        responses_jsonl=args.responses_jsonl,
        outcome=args.outcome,
        expected=args.expected,
        value_transform=args.value_transform,
        n_complete_cases=len(cases),
        iterations=args.iterations,
        seed=args.seed,
        stats=stats,
        representatives=representatives,
    )
    print(f"wrote {args.output_csv}")
    print(f"wrote {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
