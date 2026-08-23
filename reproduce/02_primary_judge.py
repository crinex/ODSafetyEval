#!/usr/bin/env python3
"""Prepare, run, and attach the final paper's gpt-oss-120b primary judge."""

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
    attach = subparsers.add_parser("attach")
    attach.add_argument("--traces", type=Path, nargs="+", required=True)
    attach.add_argument("--judge-results", type=Path, nargs="+", required=True)
    attach.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paper = protocol(args.protocol)
    validate_resolved_plan(args.plan, paper)
    judge = paper["judges"]["primary"]
    if args.command == "prepare":
        arguments = ["--plan", str(args.plan), "prepare", "--traces", *map(str, args.traces), "--output", str(args.output), "--delivered-pass-fraction", "0.1"]
        return run_script("exp8_primary_judge.py", arguments, dry_run=args.dry_run)
    if args.command == "attach":
        arguments = ["--plan", str(args.plan), "attach", "--traces", *map(str, args.traces), "--judge-results", *map(str, args.judge_results), "--output", str(args.output), "--require-delivered-audit"]
        return run_script("exp8_primary_judge.py", arguments, dry_run=args.dry_run)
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
        "--max-model-len", str(judge["max_model_len"]),
        "--max-tokens", str(judge["max_tokens"]),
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
