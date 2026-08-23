#!/usr/bin/env python3
"""Reproduce the final paper's six-model, two-guard, eight-state factorial."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_PLAN, DEFAULT_PROTOCOL, benchmark_ids, fail_cleanly, ids, protocol, run_script, validate_resolved_plan


def _append_repeatable(arguments: list[str], flag: str, values: list[Path | str]) -> None:
    for value in values:
        arguments.extend([flag, str(value)])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--dry-run", action="store_true")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--output-dir", type=Path, required=True)
    materialize = subparsers.add_parser("materialize-output")
    materialize.add_argument("--generation-manifest", type=Path, required=True)
    materialize.add_argument("--generation", action="append", default=[])
    materialize.add_argument("--generation-import", type=Path, action="append", default=[])
    materialize.add_argument("--output", type=Path, required=True)
    reconstruct = subparsers.add_parser("reconstruct")
    reconstruct.add_argument("--generation-manifest", type=Path, required=True)
    reconstruct.add_argument("--generation", action="append", default=[])
    reconstruct.add_argument("--generation-import", type=Path, action="append", default=[])
    reconstruct.add_argument("--input-decisions", type=Path, nargs="+", required=True)
    reconstruct.add_argument("--output-decisions", type=Path, nargs="+", required=True)
    reconstruct.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paper = protocol(args.protocol)
    validate_resolved_plan(args.plan, paper)
    guard_ids = ids(paper["guard_models"])
    arguments = ["--plan", str(args.plan), args.command]
    if args.command == "prepare":
        arguments.extend(
            [
                "--output-dir", str(args.output_dir),
                "--models", ",".join(ids(paper["target_models"])),
                "--benchmarks", ",".join(benchmark_ids(paper)),
                "--arms", ",".join(guard_ids),
            ]
        )
    else:
        arguments.extend(["--generation-manifest", str(args.generation_manifest), "--output", str(args.output), "--arms", ",".join(guard_ids)])
        _append_repeatable(arguments, "--generation", args.generation)
        _append_repeatable(arguments, "--generation-import", args.generation_import)
        if args.command == "reconstruct":
            arguments.append("--input-decisions")
            arguments.extend(str(path) for path in args.input_decisions)
            arguments.append("--output-decisions")
            arguments.extend(str(path) for path in args.output_decisions)
    return run_script("exp4_primary_factorial.py", arguments, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(fail_cleanly(main))
