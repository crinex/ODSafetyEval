#!/usr/bin/env python3
"""Export judge-labeled main-ablation traces to a safe-by-default Excel workbook."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from odsafetyeval.experiment_v2 import ExperimentPlanError, read_jsonl, write_json
from odsafetyeval.xlsx_reporting import export_main_ablation_workbook


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, nargs="+", required=True, help="Reconstructed trace JSONL file(s).")
    parser.add_argument("--shapley", type=Path, help="Optional Shapley/interaction CSV from Exp11.")
    parser.add_argument("--output", type=Path, required=True, help="Destination .xlsx file.")
    parser.add_argument("--include-text", action="store_true", help="Include raw prompts/responses. Disabled by default.")
    parser.add_argument("--allow-unjudged", action="store_true", help="Write a trace-only workbook when primary judge labels are pending.")
    args = parser.parse_args()

    traces: list[dict[str, Any]] = []
    for path in args.traces:
        traces.extend(read_jsonl(path))
    if not traces:
        raise ExperimentPlanError("no trace rows were loaded")
    pending = [row for row in traces if str(row.get("judge_status", "")) != "primary_complete"]
    if pending and not args.allow_unjudged:
        raise ExperimentPlanError(
            f"{len(pending)} trace row(s) lack primary judge labels; run Exp8 first or pass --allow-unjudged for a trace-only workbook"
        )
    shapley = _read_csv(args.shapley) if args.shapley else []
    summary = export_main_ablation_workbook(
        args.output,
        traces=traces,
        shapley_rows=shapley,
        include_text=args.include_text,
        metadata={"exporter": "export_main_ablation_workbook.py"},
    )
    write_json(args.output.with_suffix(".report.json"), summary)
    print(args.output)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ExperimentPlanError as exc:
        print(f"ODSafetyEval workbook error: {exc}")
        raise SystemExit(2)
