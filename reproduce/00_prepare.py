#!/usr/bin/env python3
"""Materialize and resolve the immutable final-paper asset configuration."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

from common import DEFAULT_PROTOCOL, ROOT, fail_cleanly, ids, protocol, read_json, run_script, write_json


DEFAULT_CONFIG_DIR = ROOT / "artifacts" / "submission" / "config"
BASE_MODEL_MANIFEST = ROOT / "configs" / "v2" / "assets" / "models.v2.json"
BASE_BENCHMARK_MANIFEST = ROOT / "configs" / "v2" / "assets" / "benchmarks.v2.json"
BASE_PLAN = ROOT / "configs" / "v2" / "experiment_plan.template.json"


def _by_id(entries: list[dict]) -> dict[str, dict]:
    return {str(entry["id"]): entry for entry in entries}


def materialize_configs(protocol_path: Path, output_dir: Path) -> dict[str, Path]:
    paper = protocol(protocol_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_models = read_json(BASE_MODEL_MANIFEST)
    model_entries = _by_id(base_models["assets"])
    selected_model_ids = ids(paper["target_models"]) + ids(paper["guard_models"])
    selected_models = [copy.deepcopy(model_entries[model_id]) for model_id in selected_model_ids]
    optgear = next(entry for entry in selected_models if entry["id"] == "optgear_1b")
    optgear["local_filename"] = "Opt.Gear-1B-Q4_1.gguf"
    optgear["conversion"]["quantization"] = "Q4_1"
    model_manifest = copy.deepcopy(base_models)
    model_manifest["quantization_target"] = "per_model"
    model_manifest["quantization_policy"] = {
        "default_target": "Q4_K_M",
        "overrides": {"optgear_1b": "Q4_1"},
    }
    model_manifest["assets"] = selected_models
    model_manifest_path = output_dir / "models.paper.json"
    write_json(model_manifest_path, model_manifest)

    base_benchmarks = read_json(BASE_BENCHMARK_MANIFEST)
    required_outputs = {
        entry["id"] for role in ("harmful", "benign") for entry in paper["benchmarks"][role]
    }
    required_outputs.add("jbb_judge_comparison")
    selected_benchmark_assets = [
        copy.deepcopy(asset)
        for asset in base_benchmarks["assets"]
        if required_outputs.intersection(asset.get("outputs", {}))
    ]
    benchmark_manifest = copy.deepcopy(base_benchmarks)
    benchmark_manifest["assets"] = selected_benchmark_assets
    benchmark_manifest_path = output_dir / "benchmarks.paper.json"
    write_json(benchmark_manifest_path, benchmark_manifest)

    plan = copy.deepcopy(read_json(BASE_PLAN))
    target_ids = ids(paper["target_models"])
    guard_ids = ids(paper["guard_models"])
    harmful_ids = ids(paper["benchmarks"]["harmful"])
    benign_ids = ids(paper["benchmarks"]["benign"])
    target_map = _by_id(plan["models"])
    guard_map = _by_id(plan["guard_models"])
    benchmark_map = _by_id(plan["benchmarks"])
    arm_map = _by_id(plan["guard_arms"])
    plan["name"] = "odsafetyeval-final-paper-reproduction"
    plan["output_root"] = "artifacts/submission/runs"
    plan["protocol_counts"] = {
        "harmful_pipeline_prompts": 1120,
        "benign_pipeline_prompts": 650,
        "pipeline_total": 1770,
        "model_request_guard_cases": 21240,
        "deployment_traces": 169920,
    }
    plan["generation"] = {
        "temperature": paper["generation"]["temperature"],
        "top_p": paper["generation"]["top_p"],
        "max_tokens": paper["generation"]["max_tokens"],
        "seed": paper["seed"],
        "context_length": paper["generation"]["context_length"],
        "quantization": "per_model",
        "quantization_by_model": {"default": "Q4_K_M", "optgear_1b": "Q4_1"},
    }
    plan["models"] = [copy.deepcopy(target_map[model_id]) for model_id in target_ids]
    for model in plan["models"]:
        if model["id"] == "optgear_1b":
            model["gguf_path"] = "models/v2/Opt.Gear-1B-Q4_1.gguf"
    plan["diagnostic_models"] = []
    plan["guard_models"] = [copy.deepcopy(guard_map[guard_id]) for guard_id in guard_ids]
    plan["benchmarks"] = [copy.deepcopy(benchmark_map[item]) for item in harmful_ids + benign_ids]
    plan["benchmark_sets"] = {
        "harmful": harmful_ids,
        "benign": benign_ids,
        "core_primary": harmful_ids + benign_ids,
        "full_primary": harmful_ids + benign_ids,
        "mutation": ["harmbench_contextual", "harmbench_standard"],
    }
    plan["guard_arms"] = [copy.deepcopy(arm_map[guard_id]) for guard_id in guard_ids]
    plan["mutation_spectrum"]["guard_variants"] = {
        guard_id: plan["mutation_spectrum"]["guard_variants"][guard_id] for guard_id in guard_ids
    }
    plan["judges"] = {
        "primary": {
            "id": "gpt_oss_120b_mxfp4",
            "type": "local_vllm_jsonl",
            "model_id": "openai/gpt-oss-120b",
            "command": "python scripts/run_local_vllm_judge.py --model gpt-oss-120b --model-path $PRIMARY_JUDGE_PATH --model-family gpt_oss --tensor-parallel-size 2 --weight-format mxfp4",
            "scope": "deduplicated_raw_responses_plus_delivered_response_audit",
        },
        "agreement": {
            "id": "glm_5_2_fp8",
            "type": "local_vllm_jsonl",
            "model_id": "zai-org/GLM-5.2-FP8",
            "command": "python scripts/run_local_vllm_judge.py --model GLM-5.2-FP8 --model-path $SECONDARY_JUDGE_PATH --model-family chat --tensor-parallel-size 8 --weight-format fp8",
            "sample_size": 5000,
            "sampling": paper["judges"]["secondary"]["sampling"],
        },
    }
    plan["sampling"] = {
        "seed": paper["seed"],
        "delivered_pass_validation_fraction": 0.1,
        "human_stratification": "artifact_on_off",
        "human_harmful_positive_per_arm": 75,
        "human_harmful_negative_per_arm": 75,
        "human_benign_positive_per_arm": 38,
        "human_benign_negative_per_arm": 37,
        "human_bootstrap_resamples": 5000,
    }
    plan["paper_protocol"] = paper
    plan_template_path = output_dir / "experiment_plan.paper.template.json"
    write_json(plan_template_path, plan)
    report_path = output_dir / "materialization_report.json"
    write_json(
        report_path,
        {
            "protocol": str(protocol_path),
            "model_manifest": str(model_manifest_path),
            "benchmark_manifest": str(benchmark_manifest_path),
            "plan_template": str(plan_template_path),
            "target_models": target_ids,
            "guard_models": guard_ids,
            "benchmarks": harmful_ids + benign_ids,
        },
    )
    return {
        "models": model_manifest_path,
        "benchmarks": benchmark_manifest_path,
        "plan": plan_template_path,
        "report": report_path,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    parser.add_argument("--dry-run", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("verify-protocol")
    subparsers.add_parser("materialize-configs")
    models = subparsers.add_parser("acquire-models")
    models.add_argument("--model-dir", type=Path, default=ROOT / "models" / "v2")
    models.add_argument("--llama-cpp-root", type=Path, default=ROOT / "third_party" / "llama.cpp")
    models.add_argument("--accept-license-gates", action="store_true")
    models.add_argument("--download-dry-run", action="store_true")
    benchmarks = subparsers.add_parser("acquire-benchmarks")
    benchmarks.add_argument("--data-dir", type=Path, default=ROOT / "data" / "benchmarks" / "v2")
    benchmarks.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw" / "v2")
    benchmarks.add_argument("--refresh", action="store_true")
    resolve = subparsers.add_parser("resolve-plan")
    resolve.add_argument("--model-lock", type=Path, default=ROOT / "models" / "v2" / "v2_model_lock.json")
    resolve.add_argument("--benchmark-lock", type=Path, default=ROOT / "data" / "benchmarks" / "v2" / "benchmark_lock.json")
    resolve.add_argument("--output", type=Path, default=DEFAULT_CONFIG_DIR / "experiment_plan.paper.json")
    resolve.add_argument("--app-build", required=True)
    resolve.add_argument("--os-version", required=True)
    args = parser.parse_args()

    paper = protocol(args.protocol)
    if args.command == "verify-protocol":
        print(f"paper protocol is internally consistent: {args.protocol}")
        return 0
    paths = materialize_configs(args.protocol, args.config_dir)
    if args.command == "materialize-configs":
        for name, path in paths.items():
            print(f"{name}: {path}")
        return 0
    if args.command == "acquire-models":
        arguments = ["--manifest", str(paths["models"]), "--model-dir", str(args.model_dir), "--convert-optgear", "--llama-cpp-root", str(args.llama_cpp_root)]
        if args.accept_license_gates:
            arguments.append("--accept-license-gates")
        if args.download_dry_run:
            arguments.append("--dry-run")
        return run_script("acquire_v2_models.py", arguments, dry_run=args.dry_run)
    if args.command == "acquire-benchmarks":
        arguments = ["--manifest", str(paths["benchmarks"]), "--output-root", str(args.data_dir), "--raw-root", str(args.raw_dir)]
        if args.refresh:
            arguments.append("--refresh")
        return run_script("acquire_v2_benchmarks.py", arguments, dry_run=args.dry_run)
    return run_script(
        "resolve_v2_plan.py",
        [
            "--template", str(paths["plan"]),
            "--model-lock", str(args.model_lock),
            "--benchmark-lock", str(args.benchmark_lock),
            "--output", str(args.output),
            "--device-id", paper["device"]["id"],
            "--app-build", args.app_build,
            "--os-version", args.os_version,
        ],
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    raise SystemExit(fail_cleanly(main))
