#!/usr/bin/env python3
"""Execute versioned rule-manifest guard work orders only."""

from __future__ import annotations

import argparse
from pathlib import Path

from odsafetyeval.experiment_v2 import run_rule_guard_jobs

from exp_common import top_level_error


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, nargs="+", required=True, help="Input/output guard job JSONL files for the rule-based arm.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = run_rule_guard_jobs(args.jobs, output_path=args.output)
    print(f"wrote {args.output} ({summary['decisions']} decisions; {summary['blocked']} blocked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
