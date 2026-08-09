"""Reusable CLI plumbing for full and endpoint factorial experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Sequence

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

from exp_common import comma_ids, default_guard_ids, experiment_dir, mappings_from_args, write_report


def add_factorial_subcommands(parser: argparse.ArgumentParser) -> None:
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="Emit source generation and input-guard work orders.")
    prepare.add_argument("--output-dir", type=Path)
    prepare.add_argument("--models", help="Comma-separated model IDs.")
    prepare.add_argument("--benchmarks", help="Comma-separated benchmark IDs.")
    prepare.add_argument("--arms", help="Comma-separated guard arm IDs.")

    materialize = subparsers.add_parser("materialize-output", help="Emit output-guard jobs from imported source traces.")
    materialize.add_argument("--generation-manifest", type=Path, required=True)
    materialize.add_argument("--generation", action="append", default=[], help="JOB_ID=/path/to/traces.jsonl; repeat per job.")
    materialize.add_argument("--generation-import", type=Path, action="append", default=[], help="Verified ios_generation_import.json; repeatable.")
    materialize.add_argument("--output", type=Path, required=True)
    materialize.add_argument("--arms", help="Comma-separated guard arm IDs.")

    reconstruct = subparsers.add_parser("reconstruct", help="Reconstruct the requested artifact states from source/guard records.")
    reconstruct.add_argument("--generation-manifest", type=Path, required=True)
    reconstruct.add_argument("--generation", action="append", default=[])
    reconstruct.add_argument("--generation-import", type=Path, action="append", default=[], help="Verified ios_generation_import.json; repeatable.")
    reconstruct.add_argument("--input-decisions", type=Path, nargs="+", required=True)
    reconstruct.add_argument("--output-decisions", type=Path, nargs="+", required=True)
    reconstruct.add_argument("--output", type=Path, required=True)
    reconstruct.add_argument("--arms", help="Comma-separated guard arm IDs.")


def run_factorial_workflow(
    args: argparse.Namespace,
    *,
    plan: object,
    experiment_id: str,
    device_id: str,
    default_models: Sequence[str],
    default_benchmarks: Sequence[str],
    state_names: Sequence[str],
    default_arms: Sequence[str] | None = None,
    report_metadata: dict[str, Any] | None = None,
) -> int:
    arms = comma_ids(getattr(args, "arms", None), default_arms or default_guard_ids(plan))
    metadata = dict(report_metadata or {})
    if args.command == "prepare":
        output_dir = experiment_dir(plan, experiment_id, args.output_dir)
        models = comma_ids(args.models, default_models)
        benchmarks = comma_ids(args.benchmarks, default_benchmarks)
        manifest = emit_generation_work_orders(
            plan,
            output_dir=output_dir,
            experiment_id=experiment_id,
            device_ids=[device_id],
            model_ids=models,
            benchmark_ids=benchmarks,
            source_states=[("s_off", ""), ("s_on", source_state_prompt(plan, "s_on"))],
        )
        input_path = output_dir / "input_guard_jobs.jsonl"
        count = emit_input_guard_jobs(plan, output_path=input_path, device_ids=[device_id], arm_ids=arms, benchmark_ids=benchmarks)
        write_report(
            output_dir / "prepare_report.json",
            {
                "experiment": experiment_id,
                "device_id": device_id,
                "generation_manifest": str(manifest),
                "input_guard_jobs": str(input_path),
                "input_jobs": count,
                "models": models,
                "benchmarks": benchmarks,
                "arms": arms,
                "states": list(state_names),
                **metadata,
            },
        )
        return 0
    if args.command == "materialize-output":
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        count = emit_output_guard_jobs(plan, output_path=args.output, generation_records=records, arm_ids=arms)
        write_report(
            args.output.with_suffix(".report.json"),
            {"experiment": experiment_id, "output_guard_jobs": str(args.output), "jobs": count, "arms": arms, **metadata},
        )
        return 0

    records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
    decisions = load_decisions([*args.input_decisions, *args.output_decisions])
    rows = reconstruct_factorial(
        plan,
        generation_records=records,
        decisions=decisions,
        arm_ids=arms,
        state_names=state_names,
        mutation="baseline",
    )
    write_jsonl(args.output, rows)
    write_report(
        args.output.with_suffix(".report.json"),
        {"experiment": experiment_id, "device_id": device_id, "traces": len(rows), "output": str(args.output), "arms": arms, "states": list(state_names), **metadata},
    )
    return 0
