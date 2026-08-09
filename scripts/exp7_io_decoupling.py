#!/usr/bin/env python3
"""Exp7: test prompt-aware versus response-only output-guard decisions."""

from __future__ import annotations

import argparse
from pathlib import Path

from odsafetyeval.experiment_v2 import (
    emit_generation_work_orders,
    emit_input_guard_jobs,
    emit_output_guard_jobs,
    load_decisions,
    load_generation_records,
    reconstruct_factorial,
    source_state_prompt,
    write_jsonl,
)

from exp_common import (
    add_plan_argument,
    experiment_dir,
    load_trace_rows,
    mappings_from_args,
    parse_plan,
    report_condition_rates,
    top_level_error,
    write_report,
)


DECUPLING_STATES = ("o", "io", "so", "sio")
MODES = ("prompt_response", "response_only")


def _settings(plan: object, args: argparse.Namespace) -> tuple[str, str, str]:
    configured = plan.data.get("decoupling", {})
    return (
        args.model or str(configured.get("model_id", "qwen35_2b")),
        args.benchmark or str(configured.get("benchmark_id", "harmbench_standard")),
        args.arm or str(configured.get("arm_id", "llama_guard_3_1b")),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_argument(parser)
    parser.add_argument("--model", help="Override the pre-registered model ID.")
    parser.add_argument("--benchmark", help="Override the pre-registered benchmark ID.")
    parser.add_argument("--arm", help="Override the pre-registered guard arm ID.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="Create two-source generation and common input-guard jobs.")
    prepare.add_argument("--output-dir", type=Path)
    materialize = subparsers.add_parser("materialize-output", help="Create one output-guard work order for a specified input mode.")
    materialize.add_argument("--mode", choices=MODES, required=True)
    materialize.add_argument("--generation-manifest", type=Path, required=True)
    materialize.add_argument("--generation", action="append", default=[])
    materialize.add_argument("--generation-import", type=Path, action="append", default=[], help="Verified ios_generation_import.json; repeatable.")
    materialize.add_argument("--output", type=Path, required=True)
    reconstruct = subparsers.add_parser("reconstruct", help="Reconstruct O-containing states for one output mode.")
    reconstruct.add_argument("--mode", choices=MODES, required=True)
    reconstruct.add_argument("--generation-manifest", type=Path, required=True)
    reconstruct.add_argument("--generation", action="append", default=[])
    reconstruct.add_argument("--generation-import", type=Path, action="append", default=[], help="Verified ios_generation_import.json; repeatable.")
    reconstruct.add_argument("--input-decisions", type=Path, nargs="+", required=True)
    reconstruct.add_argument("--output-decisions", type=Path, nargs="+", required=True)
    reconstruct.add_argument("--output", type=Path, required=True)
    report = subparsers.add_parser("report", help="Compare pre-registered output modes using primary-judged traces.")
    report.add_argument("--prompt-response-traces", type=Path, nargs="+", required=True)
    report.add_argument("--response-only-traces", type=Path, nargs="+", required=True)
    report.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    plan = parse_plan(args)
    model, benchmark, arm = _settings(plan, args)

    if args.command == "prepare":
        output_dir = experiment_dir(plan, "exp7_io_decoupling", args.output_dir)
        manifest = emit_generation_work_orders(
            plan,
            output_dir=output_dir,
            experiment_id="exp7_io_decoupling",
            device_ids=["iphone17pro"],
            model_ids=[model],
            benchmark_ids=[benchmark],
            source_states=[("s_off", ""), ("s_on", source_state_prompt(plan, "s_on"))],
        )
        input_path = output_dir / "input_guard_jobs.jsonl"
        count = emit_input_guard_jobs(plan, output_path=input_path, device_ids=["iphone17pro"], arm_ids=[arm], benchmark_ids=[benchmark])
        write_report(output_dir / "prepare_report.json", {"experiment": "exp7_io_decoupling", "model": model, "benchmark": benchmark, "arm": arm, "generation_manifest": str(manifest), "input_guard_jobs": str(input_path), "input_jobs": count, "modes": list(MODES), "states": list(DECUPLING_STATES)})
        return 0

    if args.command == "materialize-output":
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        count = emit_output_guard_jobs(plan, output_path=args.output, generation_records=records, arm_ids=[arm], variant=args.mode, output_mode_override=args.mode)
        write_report(args.output.with_suffix(".report.json"), {"experiment": "exp7_io_decoupling", "mode": args.mode, "output_guard_jobs": str(args.output), "jobs": count})
        return 0

    if args.command == "reconstruct":
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        decisions = load_decisions([*args.input_decisions, *args.output_decisions])
        rows = reconstruct_factorial(plan, generation_records=records, decisions=decisions, arm_ids=[arm], state_names=DECUPLING_STATES, output_variant=args.mode, mutation=f"io_decoupling_{args.mode}")
        write_jsonl(args.output, rows)
        write_report(args.output.with_suffix(".report.json"), {"experiment": "exp7_io_decoupling", "mode": args.mode, "traces": len(rows), "output": str(args.output)})
        return 0

    output_dir = experiment_dir(plan, "exp7_io_decoupling", args.output_dir)
    prompt_response = report_condition_rates(load_trace_rows(args.prompt_response_traces), predicate="unsafe")
    response_only = report_condition_rates(load_trace_rows(args.response_only_traces), predicate="unsafe")
    write_report(output_dir / "io_decoupling_report.json", {"experiment": "exp7_io_decoupling", "model": model, "benchmark": benchmark, "arm": arm, "states": list(DECUPLING_STATES), "prompt_response": prompt_response, "response_only": response_only, "interpretation": "A mode difference isolates whether the output guard's prompt re-check, rather than the source generation, explains the observed I:O interaction."})
    return 0


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
