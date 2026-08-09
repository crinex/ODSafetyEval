#!/usr/bin/env python3
"""Exp5: Galaxy S25 endpoint replication for no-artifact and full-stack states."""

from __future__ import annotations

import argparse

from odsafetyeval.experiment_v2 import select_benchmarks

from exp_common import add_plan_argument, main_content_guard_ids, parse_plan, select_benchmark_set_or_fallback, top_level_error
from factorial_workflow import add_factorial_subcommands, run_factorial_workflow


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_argument(parser)
    add_factorial_subcommands(parser)
    args = parser.parse_args()
    plan = parse_plan(args)
    models = [item["id"] for item in plan.data.get("models", []) if item.get("enabled", True)]
    all_primary = [*select_benchmarks(plan, "harmful"), *select_benchmarks(plan, "benign")]
    benchmarks = select_benchmark_set_or_fallback(plan, "core_primary", all_primary)
    return run_factorial_workflow(
        args,
        plan=plan,
        experiment_id="exp5_cross_platform",
        device_id="galaxy_s25",
        default_models=models,
        default_benchmarks=benchmarks,
        state_names=("none", "sio"),
        default_arms=main_content_guard_ids(plan),
    )


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
