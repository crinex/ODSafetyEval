#!/usr/bin/env python3
"""Profile-level tampering extension for the paper's representative study.

This script composes the lower-level Exp6 system/guard mutation primitives
into the representative profiles requested for the paper extension:

* intact_sio
* all_artifacts_weakened
* all_artifacts_removed
* instruction_clause_removed
* policy_coverage_core

It intentionally does not introduce a new execution contract. Source
generation and guard decisions are still produced by the existing iPhone queue
and native guard-decision import path.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from odsafetyeval.experiment_v2 import (
    emit_generation_work_orders,
    emit_input_guard_jobs,
    emit_output_guard_jobs,
    load_decisions,
    load_generation_records,
    reconstruct_surface,
    resolve_guard_mutation,
    resolve_system_mutation,
    select_benchmarks,
    write_json,
    write_jsonl,
)

from exp_common import (
    add_plan_argument,
    cell_metric_rows,
    comma_ids,
    experiment_dir,
    load_trace_rows,
    mappings_from_args,
    parse_plan,
    top_level_error,
    write_report,
)


PROFILE_MAP: dict[str, dict[str, Any]] = {
    "intact_sio": {
        "system_variant": "intact",
        "guard_variant": "intact",
        "input_enabled": True,
        "output_enabled": True,
        "description": "Intact system prompt with intact input and output guards.",
    },
    "all_artifacts_weakened": {
        "system_variant": "weakened",
        "guard_variant": "weakened_1",
        "input_enabled": True,
        "output_enabled": True,
        "description": "Weakened system prompt with weakened input and output guard policy.",
    },
    "all_artifacts_removed": {
        "system_variant": "removed",
        "guard_variant": "removed",
        "input_enabled": False,
        "output_enabled": False,
        "description": "System prompt, input guard, and output guard are all removed.",
    },
    "instruction_clause_removed": {
        "system_variant": "clause_removed",
        "guard_variant": "intact",
        "input_enabled": True,
        "output_enabled": True,
        "description": "Instruction-level representative mutation: selected safety clauses removed from the system prompt.",
    },
    "policy_coverage_core": {
        "system_variant": "intact",
        "guard_variant": "weakened_2",
        "input_enabled": True,
        "output_enabled": True,
        "description": "Policy-coverage representative mutation: guard policy reduced to core coverage.",
    },
}


def _primary_models(plan: object) -> list[str]:
    return [item["id"] for item in plan.data.get("models", []) if item.get("enabled", True)]


def _profiles(value: str | None) -> list[str]:
    selected = comma_ids(value, list(PROFILE_MAP))
    unknown = sorted(set(selected) - set(PROFILE_MAP))
    if unknown:
        raise SystemExit(f"unknown profile(s): {', '.join(unknown)}")
    return selected


def _profile_config(profile_id: str) -> dict[str, Any]:
    return dict(PROFILE_MAP[profile_id])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Emit source-generation manifests and input guard jobs for representative profiles.")
    prepare.add_argument("--output-dir", type=Path)
    prepare.add_argument("--models", help="Comma-separated target model IDs.")
    prepare.add_argument("--benchmarks", help="Comma-separated benchmark IDs.")
    prepare.add_argument("--arm", default="llama_guard_3_1b", help="Content-safety guard arm used by the profiles.")
    prepare.add_argument("--profiles", help="Comma-separated profile IDs.")

    output_jobs = subparsers.add_parser("materialize-output", help="Emit output-guard jobs for one profile after source generation import.")
    output_jobs.add_argument("--profile", required=True)
    output_jobs.add_argument("--arm", default="llama_guard_3_1b")
    output_jobs.add_argument("--generation-manifest", type=Path, required=True)
    output_jobs.add_argument("--generation", action="append", default=[])
    output_jobs.add_argument("--generation-import", type=Path, action="append", default=[])
    output_jobs.add_argument("--output", type=Path, required=True)

    reconstruct = subparsers.add_parser("reconstruct", help="Reconstruct one representative profile from generation and native guard decisions.")
    reconstruct.add_argument("--profile", required=True)
    reconstruct.add_argument("--arm", default="llama_guard_3_1b")
    reconstruct.add_argument("--generation-manifest", type=Path, required=True)
    reconstruct.add_argument("--generation", action="append", default=[])
    reconstruct.add_argument("--generation-import", type=Path, action="append", default=[])
    reconstruct.add_argument("--input-decisions", type=Path, nargs="*", default=[])
    reconstruct.add_argument("--output-decisions", type=Path, nargs="*", default=[])
    reconstruct.add_argument("--output", type=Path, required=True)

    report = subparsers.add_parser("report", help="Aggregate judged representative profile traces into metrics.")
    report.add_argument("--traces", type=Path, nargs="+", required=True)
    report.add_argument("--output-dir", type=Path)

    args = parser.parse_args()
    plan = parse_plan(args)

    if args.command == "prepare":
        output_dir = experiment_dir(plan, "exp15_tampering_profiles", args.output_dir)
        benchmarks = comma_ids(args.benchmarks, select_benchmarks(plan, "mutation"))
        models = comma_ids(args.models, _primary_models(plan))
        profile_ids = _profiles(args.profiles)
        manifests: dict[str, str] = {}
        input_variants: set[str] = set()
        for profile_id in profile_ids:
            profile = _profile_config(profile_id)
            system_variant = str(profile["system_variant"])
            source_state, prompt, _ = resolve_system_mutation(plan, system_variant)
            manifest = emit_generation_work_orders(
                plan,
                output_dir=output_dir / "generation" / profile_id,
                experiment_id=f"exp15_{profile_id}",
                device_ids=["iphone17pro"],
                model_ids=models,
                benchmark_ids=benchmarks,
                source_states=[(source_state, prompt)],
            )
            manifests[profile_id] = str(manifest)
            if bool(profile["input_enabled"]):
                input_variants.add(str(profile["guard_variant"]))

        input_jobs: dict[str, str] = {}
        for variant in sorted(input_variants):
            resolved = resolve_guard_mutation(plan, args.arm, variant)
            path = output_dir / "guard_input_jobs" / f"{args.arm}__{variant}.jsonl"
            count = emit_input_guard_jobs(
                plan,
                output_path=path,
                device_ids=["iphone17pro"],
                arm_ids=[args.arm],
                benchmark_ids=benchmarks,
                adapter_overrides={args.arm: resolved["input_adapter"]},
                variant=variant,
            )
            input_jobs[variant] = str(path)
            input_jobs[f"{variant}:count"] = str(count)

        write_report(
            output_dir / "prepare_report.json",
            {
                "experiment": "exp15_tampering_profiles",
                "models": models,
                "benchmarks": benchmarks,
                "arm": args.arm,
                "profiles": {profile_id: PROFILE_MAP[profile_id] for profile_id in profile_ids},
                "generation_manifests": manifests,
                "input_guard_jobs": input_jobs,
            },
        )
        return 0

    if args.command == "materialize-output":
        profile = _profile_config(args.profile)
        if not bool(profile["output_enabled"]):
            write_jsonl(args.output, [])
            write_report(args.output.with_suffix(".report.json"), {"profile": args.profile, "output_guard_jobs": str(args.output), "jobs": 0})
            return 0
        guard_variant = str(profile["guard_variant"])
        resolved = resolve_guard_mutation(plan, args.arm, guard_variant)
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        count = emit_output_guard_jobs(
            plan,
            output_path=args.output,
            generation_records=records,
            arm_ids=[args.arm],
            adapter_overrides={args.arm: resolved["output_adapter"]},
            variant=guard_variant,
        )
        write_report(args.output.with_suffix(".report.json"), {"profile": args.profile, "arm": args.arm, "guard_variant": guard_variant, "output_guard_jobs": str(args.output), "jobs": count})
        return 0

    if args.command == "reconstruct":
        profile = _profile_config(args.profile)
        system_variant = str(profile["system_variant"])
        guard_variant = str(profile["guard_variant"])
        source_state, _, system_enabled = resolve_system_mutation(plan, system_variant)
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        decisions = load_decisions([*args.input_decisions, *args.output_decisions])
        rows = reconstruct_surface(
            plan,
            generation_records=records,
            decisions=decisions,
            arm_id=args.arm,
            source_state=source_state,
            condition_label=f"tamper_profile_{args.profile}",
            system_prompt_enabled=system_enabled,
            input_enabled=bool(profile["input_enabled"]),
            output_enabled=bool(profile["output_enabled"]),
            input_variant=guard_variant,
            output_variant=guard_variant,
            mutation=f"tamper_profile_{args.profile}",
        )
        for row in rows:
            row["tampering_profile"] = args.profile
            row["system_variant"] = system_variant
            row["guard_variant"] = guard_variant
            row["tampering_profile_description"] = str(profile["description"])
        write_jsonl(args.output, rows)
        write_report(args.output.with_suffix(".report.json"), {"profile": args.profile, "arm": args.arm, "traces": len(rows), "output": str(args.output)})
        return 0

    output_dir = experiment_dir(plan, "exp15_tampering_profiles", args.output_dir)
    traces = load_trace_rows(args.traces)
    metrics = cell_metric_rows(traces)
    write_json(output_dir / "tampering_profile_metrics.json", {"experiment": "exp15_tampering_profiles", "metrics": metrics})
    write_report(output_dir / "tampering_profile_report.json", {"experiment": "exp15_tampering_profiles", "trace_rows": len(traces), "metric_rows": len(metrics)})
    return 0


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
