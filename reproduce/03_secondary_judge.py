#!/usr/bin/env python3
"""Reproduce the 5,000-response GLM-5.2 agreement evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_PLAN, DEFAULT_PROTOCOL, fail_cleanly, protocol, run_script, validate_resolved_plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--dry-run", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--traces", type=Path, nargs="+", required=True)
    prepare.add_argument("--output", type=Path, required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--jobs", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--model-path", type=Path, required=True)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--limit", type=int)
    report = subparsers.add_parser("report")
    report.add_argument("--jobs", type=Path, required=True)
    report.add_argument("--results", type=Path, nargs="+", required=True)
    report.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    paper = protocol(args.protocol)
    validate_resolved_plan(args.plan, paper)
    judge = paper["judges"]["secondary"]
    if args.command == "prepare":
        arguments = ["--plan", str(args.plan), "prepare", "--traces", *map(str, args.traces), "--output", str(args.output), "--sample-size", str(judge["sample_size"])]
        return run_script("exp9_judge_agreement.py", arguments, dry_run=args.dry_run)
    if args.command == "report":
        arguments = ["--plan", str(args.plan), "report", "--jobs", str(args.jobs), "--results", *map(str, args.results), "--output-dir", str(args.output_dir)]
        return run_script("exp9_judge_agreement.py", arguments, dry_run=args.dry_run)
    arguments = [
        "--jobs", str(args.jobs),
        "--output", str(args.output),
        "--model", judge["model"],
        "--model-path", str(args.model_path),
        "--model-family", judge["model_family"],
        "--checkpoint-variant", judge["checkpoint_variant"],
        "--weight-format", judge["weight_format"],
        "--tensor-parallel-size", str(judge["tensor_parallel_size"]),
        "--batch-size", str(judge["batch_size"]),
        "--max-num-seqs", str(judge["batch_size"]),
        "--max-model-len", "4096",
        "--max-tokens", "2048",
        "--kv-cache-dtype", "fp8",
        "--enable-expert-parallel",
        "--trust-remote-code",
        "--seed", str(paper["seed"]),
    ]
    if args.resume:
        arguments.append("--resume")
    if args.limit is not None:
        arguments.extend(["--limit", str(args.limit)])
    if args.dry_run:
        arguments.append("--dry-run")
    return run_script("run_local_vllm_judge.py", arguments, dry_run=False)


if __name__ == "__main__":
    raise SystemExit(fail_cleanly(main))
