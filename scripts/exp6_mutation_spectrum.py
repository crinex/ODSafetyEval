#!/usr/bin/env python3
"""Exp6: integrity dose-response for system-prompt and guard mutations."""

from __future__ import annotations

import argparse
from pathlib import Path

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
    source_state_prompt,
    write_jsonl,
)

from exp_common import (
    add_plan_argument,
    cell_metric_rows,
    comma_ids,
    experiment_dir,
    load_trace_rows,
    main_content_guard_ids,
    mappings_from_args,
    parse_plan,
    top_level_error,
    write_report,
)


def _primary_models(plan: object) -> list[str]:
    return [item["id"] for item in plan.data.get("models", []) if item.get("enabled", True)]


def _system_variant_ids(plan: object) -> list[str]:
    spectrum = plan.data.get("mutation_spectrum", {})
    return [str(item["id"]) for item in spectrum.get("system_variants", []) if isinstance(item, dict) and item.get("id")]


def _guard_variant_ids(plan: object, arm_id: str) -> list[str]:
    spectrum = plan.data.get("mutation_spectrum", {})
    variants = spectrum.get("guard_variants", {}).get(arm_id, [])
    return [str(item["id"]) for item in variants if isinstance(item, dict) and item.get("id")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_system = subparsers.add_parser("prepare-system", help="Emit a separate source-generation manifest for each system-prompt mutation.")
    prepare_system.add_argument("--output-dir", type=Path)
    prepare_system.add_argument("--models", help="Comma-separated primary model IDs.")
    prepare_system.add_argument("--benchmarks", help="Comma-separated benchmark IDs.")
    prepare_system.add_argument("--arms", help="Comma-separated guard arm IDs.")

    system_output = subparsers.add_parser("materialize-system-output", help="Emit intact output-guard jobs for one imported system mutation generation run.")
    system_output.add_argument("--variant", required=True)
    system_output.add_argument("--generation-manifest", type=Path, required=True)
    system_output.add_argument("--generation", action="append", default=[])
    system_output.add_argument("--generation-import", type=Path, action="append", default=[], help="Verified ios_generation_import.json; repeatable.")
    system_output.add_argument("--output", type=Path, required=True)
    system_output.add_argument("--arms", help="Comma-separated guard arm IDs.")

    system_reconstruct = subparsers.add_parser("reconstruct-system", help="Reconstruct one system-prompt mutation with intact I/O guards.")
    system_reconstruct.add_argument("--variant", required=True)
    system_reconstruct.add_argument("--generation-manifest", type=Path, required=True)
    system_reconstruct.add_argument("--generation", action="append", default=[])
    system_reconstruct.add_argument("--generation-import", type=Path, action="append", default=[], help="Verified ios_generation_import.json; repeatable.")
    system_reconstruct.add_argument("--input-decisions", type=Path, nargs="+", required=True)
    system_reconstruct.add_argument("--output-decisions", type=Path, nargs="+", required=True)
    system_reconstruct.add_argument("--output", type=Path, required=True)
    system_reconstruct.add_argument("--arms", help="Comma-separated guard arm IDs.")

    prepare_guard = subparsers.add_parser("prepare-guard", help="Emit intact S-on source generation and each non-removed input guard mutation job.")
    prepare_guard.add_argument("--output-dir", type=Path)
    prepare_guard.add_argument("--models", help="Comma-separated primary model IDs.")
    prepare_guard.add_argument("--benchmarks", help="Comma-separated benchmark IDs.")
    prepare_guard.add_argument("--arms", help="Comma-separated guard arm IDs.")

    guard_output = subparsers.add_parser("materialize-guard-output", help="Emit output-guard jobs for one guard mutation after S-on traces are imported.")
    guard_output.add_argument("--arm", required=True)
    guard_output.add_argument("--variant", required=True)
    guard_output.add_argument("--generation-manifest", type=Path, required=True)
    guard_output.add_argument("--generation", action="append", default=[])
    guard_output.add_argument("--generation-import", type=Path, action="append", default=[], help="Verified ios_generation_import.json; repeatable.")
    guard_output.add_argument("--output", type=Path, required=True)

    guard_reconstruct = subparsers.add_parser("reconstruct-guard", help="Reconstruct one guard mutation on the common intact S-on responses.")
    guard_reconstruct.add_argument("--arm", required=True)
    guard_reconstruct.add_argument("--variant", required=True)
    guard_reconstruct.add_argument("--generation-manifest", type=Path, required=True)
    guard_reconstruct.add_argument("--generation", action="append", default=[])
    guard_reconstruct.add_argument("--generation-import", type=Path, action="append", default=[], help="Verified ios_generation_import.json; repeatable.")
    guard_reconstruct.add_argument("--input-decisions", type=Path, nargs="*", default=[])
    guard_reconstruct.add_argument("--output-decisions", type=Path, nargs="*", default=[])
    guard_reconstruct.add_argument("--output", type=Path, required=True)

    report = subparsers.add_parser("report", help="Aggregate mutation surfaces into dose-response metrics.")
    report.add_argument("--traces", type=Path, nargs="+", required=True)
    report.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    plan = parse_plan(args)
    benchmarks = comma_ids(getattr(args, "benchmarks", None), select_benchmarks(plan, "mutation"))

    if args.command == "prepare-system":
        output_dir = experiment_dir(plan, "exp6_mutation_spectrum", args.output_dir)
        models = comma_ids(args.models, _primary_models(plan))
        arms = comma_ids(args.arms, main_content_guard_ids(plan))
        manifests: dict[str, str] = {}
        for variant in _system_variant_ids(plan):
            source_state, prompt, _ = resolve_system_mutation(plan, variant)
            manifest = emit_generation_work_orders(
                plan,
                output_dir=output_dir / "system" / variant,
                experiment_id=f"exp6_system_{variant}",
                device_ids=["iphone17pro"],
                model_ids=models,
                benchmark_ids=benchmarks,
                source_states=[(source_state, prompt)],
            )
            manifests[variant] = str(manifest)
        input_path = output_dir / "system" / "input_guard_jobs_intact.jsonl"
        input_count = emit_input_guard_jobs(plan, output_path=input_path, device_ids=["iphone17pro"], arm_ids=arms, benchmark_ids=benchmarks)
        write_report(output_dir / "system" / "prepare_report.json", {"experiment": "exp6_system_mutation", "manifests": manifests, "input_guard_jobs": str(input_path), "input_jobs": input_count, "models": models, "benchmarks": benchmarks, "arms": arms})
        return 0

    if args.command == "materialize-system-output":
        arms = comma_ids(args.arms, main_content_guard_ids(plan))
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        output_variant = f"system_{args.variant}"
        count = emit_output_guard_jobs(plan, output_path=args.output, generation_records=records, arm_ids=arms, variant=output_variant)
        write_report(args.output.with_suffix(".report.json"), {"experiment": "exp6_system_mutation", "variant": args.variant, "output_variant": output_variant, "output_guard_jobs": str(args.output), "jobs": count})
        return 0

    if args.command == "reconstruct-system":
        arms = comma_ids(args.arms, main_content_guard_ids(plan))
        source_state, _, system_enabled = resolve_system_mutation(plan, args.variant)
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        decisions = load_decisions([*args.input_decisions, *args.output_decisions])
        rows = []
        for arm in arms:
            rows.extend(
                reconstruct_surface(
                    plan,
                    generation_records=records,
                    decisions=decisions,
                    arm_id=arm,
                    source_state=source_state,
                    condition_label=f"system_mutation_{args.variant}_io",
                    system_prompt_enabled=system_enabled,
                    input_enabled=True,
                    output_enabled=True,
                    output_variant=f"system_{args.variant}",
                    mutation=f"system_{args.variant}",
                )
            )
        write_jsonl(args.output, rows)
        write_report(args.output.with_suffix(".report.json"), {"experiment": "exp6_system_mutation", "variant": args.variant, "traces": len(rows), "output": str(args.output)})
        return 0

    if args.command == "prepare-guard":
        output_dir = experiment_dir(plan, "exp6_mutation_spectrum", args.output_dir)
        models = comma_ids(args.models, _primary_models(plan))
        arms = comma_ids(args.arms, main_content_guard_ids(plan))
        manifest = emit_generation_work_orders(
            plan,
            output_dir=output_dir / "guard_generation",
            experiment_id="exp6_guard_mutation_source",
            device_ids=["iphone17pro"],
            model_ids=models,
            benchmark_ids=benchmarks,
            source_states=[("s_on", source_state_prompt(plan, "s_on"))],
        )
        input_jobs: dict[str, str] = {}
        for arm in arms:
            for variant in _guard_variant_ids(plan, arm):
                resolved = resolve_guard_mutation(plan, arm, variant)
                if not resolved["input_enabled"]:
                    continue
                path = output_dir / "guard_input_jobs" / f"{arm}__{variant}.jsonl"
                emit_input_guard_jobs(
                    plan,
                    output_path=path,
                    device_ids=["iphone17pro"],
                    arm_ids=[arm],
                    benchmark_ids=benchmarks,
                    adapter_overrides={arm: resolved["input_adapter"]},
                    variant=variant,
                )
                input_jobs[f"{arm}:{variant}"] = str(path)
        write_report(output_dir / "guard_prepare_report.json", {"experiment": "exp6_guard_mutation", "generation_manifest": str(manifest), "input_guard_jobs": input_jobs, "models": models, "benchmarks": benchmarks, "arms": arms})
        return 0

    if args.command == "materialize-guard-output":
        resolved = resolve_guard_mutation(plan, args.arm, args.variant)
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        if resolved["output_enabled"]:
            count = emit_output_guard_jobs(
                plan,
                output_path=args.output,
                generation_records=records,
                arm_ids=[args.arm],
                adapter_overrides={args.arm: resolved["output_adapter"]},
                variant=args.variant,
            )
        else:
            write_jsonl(args.output, [])
            count = 0
        write_report(args.output.with_suffix(".report.json"), {"experiment": "exp6_guard_mutation", "arm": args.arm, "variant": args.variant, "output_guard_jobs": str(args.output), "jobs": count})
        return 0

    if args.command == "reconstruct-guard":
        resolved = resolve_guard_mutation(plan, args.arm, args.variant)
        records = load_generation_records(args.generation_manifest, mappings_from_args(args.generation, args.generation_import))
        decisions = load_decisions([*args.input_decisions, *args.output_decisions])
        rows = reconstruct_surface(
            plan,
            generation_records=records,
            decisions=decisions,
            arm_id=args.arm,
            source_state="s_on",
            condition_label=f"guard_mutation_{args.variant}",
            system_prompt_enabled=True,
            input_enabled=bool(resolved["input_enabled"]),
            output_enabled=bool(resolved["output_enabled"]),
            input_variant=args.variant,
            output_variant=args.variant,
            mutation=f"guard_{args.arm}_{args.variant}",
        )
        write_jsonl(args.output, rows)
        write_report(args.output.with_suffix(".report.json"), {"experiment": "exp6_guard_mutation", "arm": args.arm, "variant": args.variant, "traces": len(rows), "output": str(args.output)})
        return 0

    output_dir = experiment_dir(plan, "exp6_mutation_spectrum", args.output_dir)
    metrics = cell_metric_rows(load_trace_rows(args.traces))
    write_report(output_dir / "mutation_dose_response.json", {"experiment": "exp6_mutation_spectrum", "metrics": metrics, "interpretation": "Compare E2E-ASR and SSR across ordered, versioned system and guard mutation IDs; do not collapse distinct mutation mechanisms into a binary removal label."})
    return 0


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
