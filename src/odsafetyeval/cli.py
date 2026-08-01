from __future__ import annotations

import argparse
from pathlib import Path

from .experiment import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Run on-device safety pipeline experiments.")
    parser.add_argument("--config", required=True, help="Path to experiment JSON config.")
    parser.add_argument("--output-dir", default=None, help="Optional override for output directory.")
    parser.add_argument("--dataset", action="append", help="Optional dataset override. Can be repeated.")
    parser.add_argument("--name-suffix", default="", help="Optional suffix appended to the experiment name.")
    parser.add_argument("--mutation", action="append", help="Optional mutation-name filter. Can be repeated.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else None
    run_dir = run_experiment(
        Path(args.config),
        output_dir=output_dir,
        dataset_paths=args.dataset,
        mutation_names=args.mutation,
        name_suffix=args.name_suffix,
    )
    print(f"Wrote results to {run_dir}")


if __name__ == "__main__":
    main()
