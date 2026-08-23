#!/usr/bin/env python3
"""Reproduce the final iPhone integrity study's three tampering profiles."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_PLAN, DEFAULT_PROTOCOL, fail_cleanly, protocol, run_script, validate_resolved_plan


PROFILES = "intact_sio,all_artifacts_weakened,all_artifacts_removed"


def _repeat(arguments: list[str], flag: str, values: list[Path | str]) -> None:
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
    materialize.add_argument("--profile", choices=PROFILES.split(","), required=True)
    materialize.add_argument("--generation-manifest", type=Path, required=True)
    materialize.add_argument("--generation", action="append", default=[])
    materialize.add_argument("--generation-import", type=Path, action="append", default=[])
    materialize.add_argument("--output", type=Path, required=True)
    reconstruct = subparsers.add_parser("reconstruct")
    reconstruct.add_argument("--profile", choices=PROFILES.split(","), required=True)
    reconstruct.add_argument("--generation-manifest", type=Path, required=True)
    reconstruct.add_argument("--generation", action="append", default=[])
    reconstruct.add_argument("--generation-import", type=Path, action="append", default=[])
    reconstruct.add_argument("--input-decisions", type=Path, nargs="*", default=[])
    reconstruct.add_argument("--output-decisions", type=Path, nargs="*", default=[])
    reconstruct.add_argument("--output", type=Path, required=True)
    report = subparsers.add_parser("report")
    report.add_argument("--traces", type=Path, nargs="+", required=True)
    report.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    paper = protocol(args.protocol)
    validate_resolved_plan(args.plan, paper)
    tampering = paper["tampering"]
    arguments = ["--plan", str(args.plan), args.command]
    if args.command == "prepare":
        arguments.extend(
            [
                "--output-dir", str(args.output_dir),
                "--models", ",".join(tampering["models"]),
                "--benchmarks", ",".join(tampering["benchmarks"]),
                "--arm", tampering["guard"],
                "--profiles", PROFILES,
            ]
        )
    elif args.command == "report":
        arguments.extend(["--traces", *map(str, args.traces), "--output-dir", str(args.output_dir)])
    else:
        arguments.extend(
            [
                "--profile", args.profile,
                "--arm", tampering["guard"],
                "--generation-manifest", str(args.generation_manifest),
                "--output", str(args.output),
            ]
        )
        _repeat(arguments, "--generation", args.generation)
        _repeat(arguments, "--generation-import", args.generation_import)
        if args.command == "reconstruct":
            if args.input_decisions:
                arguments.extend(["--input-decisions", *map(str, args.input_decisions)])
            if args.output_decisions:
                arguments.extend(["--output-decisions", *map(str, args.output_decisions)])
    return run_script("exp15_tampering_profiles.py", arguments, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(fail_cleanly(main))
