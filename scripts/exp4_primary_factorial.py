#!/usr/bin/env python3
"""Exp4: two-source iPhone main ablation with reconstructed 8-state results."""

from __future__ import annotations

import argparse

from odsafetyeval.experiment_v2 import MAIN_ABLATION_STATE_ORDER, main_ablation_state_metadata, select_benchmarks

from exp_common import (
    add_plan_argument,
    main_content_guard_ids,
    parse_plan,
    select_benchmark_set_or_fallback,
    top_level_error,
)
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
        experiment_id="exp4_primary_factorial",
        device_id="iphone17pro",
        default_models=models,
        default_benchmarks=benchmarks,
        state_names=MAIN_ABLATION_STATE_ORDER,
        default_arms=main_content_guard_ids(plan),
        report_metadata={
            "main_ablation": {
                "base_component_states": [main_ablation_state_metadata(state) for state in MAIN_ABLATION_STATE_ORDER[:4]],
                "derived_composition_states": [main_ablation_state_metadata(state) for state in MAIN_ABLATION_STATE_ORDER[4:]],
                "target_source_generations": ["model_only (S=off)", "S (S=on)"],
                "guard_decision_stages": ["I (prompt only)", "O (prompt + matching source response)"],
            }
        },
    )


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
