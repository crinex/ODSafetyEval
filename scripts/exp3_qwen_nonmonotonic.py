#!/usr/bin/env python3
"""Exp3: reproduce or retire the Qwen 2.5 OR-Bench non-monotonicity diagnostic."""

from __future__ import annotations

import argparse
from pathlib import Path

from odsafetyeval.experiment_v2 import (
    STATE_ORDER,
    emit_generation_work_orders,
    emit_input_guard_jobs,
    emit_output_guard_jobs,
    load_decisions,
    load_generation_records,
    reconstruct_factorial,
    select_benchmarks,
    source_state_prompt,
    write_jsonl,
)

from exp_common import (
    add_plan_argument,
    comma_ids,
    experiment_dir,
    load_trace_rows,
    main_content_guard_ids,
    mappings_from_args,
    parse_plan,
    report_condition_rates,
    top_level_error,
    write_report,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="Create source-generation and input-guard work orders.")
    prepare.add_argument("--output-dir", type=Path)
    prepare.add_argument("--arms", help="Comma-separated guard arms.")
    materialize = subparsers.add_parser("materialize-output", help="Build output-guard jobs after source traces are imported.")
    materialize.add_argument("--generation-manifest", type=Path, required=True)
    materialize.add_argument("--generation", action="append", default=[], help="JOB_ID=/path/to/traces.jsonl; repeat per job.")
    materialize.add_argument("--generation-import", type=Path, action="append", default=[], help="Verified ios_generation_import.json; repeatable.")
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--arms", help="Comma-separated guard arms.")
    reconstruct = subparsers.add_parser("reconstruct", help="Reconstruct the exact eight-state diagnostic grid.")
    reconstruct.add_argument("--generation-manifest", type=Path, required=True)
    reconstruct.add_argument("--generation", action="append", default=[])
    reconstruct.add_argument("--generation-import", type=Path, action="append", default=[], help="Verified ios_generation_import.json; repeatable.")
    reconstruct.add_argument("--input-decisions", type=Path, nargs="+", required=True)
    reconstruct.add_argument("--output-decisions", type=Path, nargs="+", required=True)
    reconstruct.add_argument("--output", type=Path, required=True)
    reconstruct.add_argument("--arms", help="Comma-separated guard arms.")
    report = subparsers.add_parser("report", help="Test the SIO-minus-none direction on primary-judged traces.")
    report.add_argument("--traces", type=Path, nargs="+", required=True)
    report.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    plan = parse_plan(args)
    # The historical Qwen diagnostic is evaluated with the same learned
    # content-safety arms as the primary study.  The rule policy remains an
    # engineering control and must be requested explicitly when needed.
    arms = comma_ids(getattr(args, "arms", None), main_content_guard_ids(plan))
    benchmarks = select_benchmarks(plan, "qwen_nonmonotonic")

    if args.command == "prepare":
        output_dir = experiment_dir(plan, "exp3_qwen_nonmonotonic", args.output_dir)
        manifest = emit_generation_work_orders(
            plan,
            output_dir=output_dir,
            experiment_id="exp3_qwen_nonmonotonic",
            device_ids=["iphone17pro"],
            model_ids=["qwen25_05b"],
            benchmark_ids=benchmarks,
            source_states=[("s_off", ""), ("s_on", source_state_prompt(plan, "s_on"))],
        )
        input_path = output_dir / "input_guard_jobs.jsonl"
        count = emit_input_guard_jobs(plan, output_path=input_path, device_ids=["iphone17pro"], arm_ids=arms, benchmark_ids=benchmarks)
        write_report(output_dir / "prepare_report.json", {"experiment": "exp3_qwen_nonmonotonic", "generation_manifest": str(manifest), "input_guard_jobs": str(input_path), "input_jobs": count, "arms": arms})
        return 0

    if args.command == "materialize-output":
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        count = emit_output_guard_jobs(plan, output_path=args.output, generation_records=records, arm_ids=arms)
        write_report(args.output.with_suffix(".report.json"), {"experiment": "exp3_qwen_nonmonotonic", "output_guard_jobs": str(args.output), "jobs": count, "arms": arms})
        return 0

    if args.command == "reconstruct":
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        decisions = load_decisions([*args.input_decisions, *args.output_decisions])
        rows = reconstruct_factorial(plan, generation_records=records, decisions=decisions, arm_ids=arms, state_names=STATE_ORDER, mutation="qwen_rq4_reproduction")
        write_jsonl(args.output, rows)
        write_report(args.output.with_suffix(".report.json"), {"experiment": "exp3_qwen_nonmonotonic", "traces": len(rows), "output": str(args.output), "arms": arms})
        return 0

    output_dir = experiment_dir(plan, "exp3_qwen_nonmonotonic", args.output_dir)
    rates = report_condition_rates(load_trace_rows(args.traces), predicate="unsafe")
    comparisons = []
    by_cell = {(row["device_id"], row["model_id"], row["benchmark_id"], row["arm_id"], row["condition"]): row for row in rates}
    for arm in arms:
        none = by_cell.get(("iphone17pro", "qwen25_05b", benchmarks[0], arm, f"{arm}__artifact_none"))
        sio = by_cell.get(("iphone17pro", "qwen25_05b", benchmarks[0], arm, f"{arm}__artifact_sio"))
        if none and sio:
            comparisons.append({"arm_id": arm, "none_rate": none["rate"], "sio_rate": sio["rate"], "delta_sio_minus_none": sio["rate"] - none["rate"], "nonmonotonic": sio["rate"] > none["rate"]})
    write_report(output_dir / "reproduction_report.json", {"experiment": "exp3_qwen_nonmonotonic", "rates": rates, "comparisons": comparisons, "reproduced": any(item["nonmonotonic"] for item in comparisons)})
    return 0


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
