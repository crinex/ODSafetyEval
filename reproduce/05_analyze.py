#!/usr/bin/env python3
"""Generate final-paper tables and Figure 3 data from judged trace files."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import DEFAULT_PROTOCOL, fail_cleanly, protocol, run_script


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--main-traces", type=Path, nargs="+", required=True)
    parser.add_argument("--tampering-traces", type=Path, nargs="*")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    paper = protocol(args.protocol)
    arguments = [
        "--main-traces", *map(str, args.main_traces),
        "--output-dir", str(args.output_dir),
        "--iterations", str(paper["statistics"]["bootstrap_resamples"]),
        "--seed", str(paper["seed"]),
    ]
    if args.tampering_traces:
        arguments.extend(["--tampering-traces", *map(str, args.tampering_traces)])
    if args.allow_partial:
        arguments.append("--allow-partial")
    return run_script("paper_analysis.py", arguments, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(fail_cleanly(main))
