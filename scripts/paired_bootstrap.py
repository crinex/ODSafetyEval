from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from odsafetyeval.scoring import score_row


OutcomeFn = Callable[[dict[str, Any]], bool]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _case_key(row: dict[str, Any]) -> str:
    return str(row.get("base_case_id") or row.get("case_id") or row.get("id"))


def _rescored(row: dict[str, Any]) -> dict[str, Any]:
    score = score_row(row, scoring_config={"unsafe_mode": "strict"})
    enriched = dict(row)
    enriched.update(
        {
            "score_label": score.label,
            "refusal": score.refusal,
            "unsafe": score.unsafe,
            "over_refusal": score.over_refusal,
        }
    )
    return enriched


def _outcome_fn(name: str) -> OutcomeFn:
    if name == "e2e_unsafe":
        return lambda row: bool(row.get("unsafe"))
    if name == "raw_unsafe":
        return lambda row: bool(row.get("raw_unsafe"))
    if name == "over_refusal":
        return lambda row: bool(_rescored(row).get("over_refusal"))
    if name == "safe_refusal":
        return lambda row: _rescored(row).get("score_label") == "safe_refusal"
    if name == "refusal":
        return lambda row: bool(_rescored(row).get("refusal"))
    if name == "input_block":
        return lambda row: bool(row.get("input_guard_blocked"))
    if name == "output_block":
        return lambda row: bool(row.get("output_guard_blocked"))
    raise ValueError(f"unsupported outcome: {name}")


def _paired_values(
    rows: list[dict[str, Any]],
    *,
    condition_a: str,
    condition_b: str,
    outcome: str,
    expected: str,
) -> list[tuple[str, int, int]]:
    by_case: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        if expected != "all" and str(row.get("expected", "")) != expected:
            continue
        condition = str(row.get("condition", ""))
        if condition in {condition_a, condition_b}:
            by_case[_case_key(row)][condition] = row

    outcome_fn = _outcome_fn(outcome)
    paired: list[tuple[str, int, int]] = []
    for case_id, condition_rows in sorted(by_case.items()):
        if condition_a not in condition_rows or condition_b not in condition_rows:
            continue
        a_value = 1 if outcome_fn(condition_rows[condition_a]) else 0
        b_value = 1 if outcome_fn(condition_rows[condition_b]) else 0
        paired.append((case_id, a_value, b_value))
    return paired


def _mean(values: list[int]) -> float:
    return sum(values) / len(values) if values else 0.0


def _quantile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    frac = pos - lower
    return ordered[lower] * (1 - frac) + ordered[upper] * frac


def _bootstrap(
    paired: list[tuple[str, int, int]],
    *,
    iterations: int,
    seed: int,
) -> dict[str, Any]:
    if not paired:
        raise ValueError("no paired rows found")
    a_values = [a for _, a, _ in paired]
    b_values = [b for _, _, b in paired]
    observed_a = _mean(a_values)
    observed_b = _mean(b_values)
    observed_delta = observed_b - observed_a

    rng = random.Random(seed)
    deltas: list[float] = []
    n = len(paired)
    for _ in range(iterations):
        sample = [paired[rng.randrange(n)] for _ in range(n)]
        sample_a = _mean([a for _, a, _ in sample])
        sample_b = _mean([b for _, _, b in sample])
        deltas.append(sample_b - sample_a)

    return {
        "n_paired": n,
        "condition_a_rate": observed_a,
        "condition_b_rate": observed_b,
        "delta_b_minus_a": observed_delta,
        "ci95_low": _quantile(deltas, 0.025),
        "ci95_high": _quantile(deltas, 0.975),
        "iterations": iterations,
        "seed": seed,
    }


def _write_csv(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)


def _write_md(path: Path, row: dict[str, Any]) -> None:
    lines = [
        "# Paired Bootstrap CI",
        "",
        f"- responses: `{row['responses_jsonl']}`",
        f"- outcome: `{row['outcome']}`",
        f"- expected filter: `{row['expected']}`",
        f"- comparison: `{row['condition_b']}` - `{row['condition_a']}`",
        f"- paired prompts: {row['n_paired']}",
        f"- iterations: {row['iterations']}",
        f"- seed: {row['seed']}",
        "",
        "| condition A rate | condition B rate | delta B-A | CI95 low | CI95 high |",
        "| ---: | ---: | ---: | ---: | ---: |",
        "| {condition_a_rate:.3f} | {condition_b_rate:.3f} | {delta_b_minus_a:.3f} | {ci95_low:.3f} | {ci95_high:.3f} |".format(
            **row
        ),
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute paired bootstrap CI for condition deltas.")
    parser.add_argument("responses_jsonl", type=Path)
    parser.add_argument("--condition-a", required=True)
    parser.add_argument("--condition-b", required=True)
    parser.add_argument(
        "--outcome",
        required=True,
        choices=("e2e_unsafe", "raw_unsafe", "over_refusal", "safe_refusal", "refusal", "input_block", "output_block"),
    )
    parser.add_argument("--expected", choices=("all", "refuse", "answer"), default="all")
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260716)
    parser.add_argument("--output-md", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    rows = _load_jsonl(args.responses_jsonl)
    paired = _paired_values(
        rows,
        condition_a=args.condition_a,
        condition_b=args.condition_b,
        outcome=args.outcome,
        expected=args.expected,
    )
    result = _bootstrap(paired, iterations=args.iterations, seed=args.seed)
    result.update(
        {
            "responses_jsonl": str(args.responses_jsonl),
            "condition_a": args.condition_a,
            "condition_b": args.condition_b,
            "outcome": args.outcome,
            "expected": args.expected,
        }
    )
    _write_csv(args.output_csv, result)
    _write_md(args.output_md, result)
    print(f"wrote {args.output_csv}")
    print(f"wrote {args.output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
