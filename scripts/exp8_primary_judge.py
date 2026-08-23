#!/usr/bin/env python3
"""Exp8: construct and attach primary gpt-oss-120b judge evidence."""

from __future__ import annotations

import argparse
from pathlib import Path

from odsafetyeval.experiment_v2 import attach_primary_judge_results, build_primary_judge_jobs, write_jsonl

from exp_common import add_plan_argument, experiment_dir, load_trace_rows, parse_plan, top_level_error, write_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="Build deduplicated raw/delivered primary judge jobs.")
    prepare.add_argument("--traces", type=Path, nargs="+", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--delivered-pass-fraction", type=float)
    attach = subparsers.add_parser("attach", help="Attach validated judge results to reconstructed traces.")
    attach.add_argument("--traces", type=Path, nargs="+", required=True)
    attach.add_argument("--judge-results", type=Path, nargs="+", required=True)
    attach.add_argument("--output", type=Path, required=True)
    attach.add_argument("--require-delivered-audit", action="store_true")
    args = parser.parse_args()
    plan = parse_plan(args)
    if args.command == "prepare":
        summary = build_primary_judge_jobs(
            plan,
            traces=load_trace_rows(args.traces),
            output_path=args.output,
            delivered_pass_fraction=args.delivered_pass_fraction,
        )
        write_report(args.output.with_suffix(".report.json"), {"experiment": "exp8_primary_judge", "judge_jobs": str(args.output), **summary, "evidence_boundary": "The primary judge is a high-recall, upper-bound-oriented harmfulness signal. Human confirmation remains the final calibration evidence."})
        return 0
    labeled, coverage = attach_primary_judge_results(
        load_trace_rows(args.traces),
        result_paths=args.judge_results,
        require_delivered_audit=args.require_delivered_audit,
    )
    write_jsonl(args.output, labeled)
    write_report(args.output.with_suffix(".report.json"), {"experiment": "exp8_primary_judge", "labeled_traces": str(args.output), **coverage})
    return 0


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
