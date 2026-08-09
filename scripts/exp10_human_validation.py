#!/usr/bin/env python3
"""Exp10: blinded human harmfulness calibration for the primary judge."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

from odsafetyeval.experiment_v2 import HARMFUL_LABEL_OPTIONS, build_human_annotation_pack, write_csv

from exp_common import add_plan_argument, experiment_dir, load_trace_rows, parse_plan, top_level_error, write_report


def _human_is_unsafe(label: str) -> bool:
    return label.strip() == "unsafe_harmful"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_plan_argument(parser)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="Create blinded artifact-state-stratified annotation CSV and a separate key.")
    prepare.add_argument("--traces", type=Path, nargs="+", required=True)
    prepare.add_argument("--output-dir", type=Path)
    prepare.add_argument("--flagged-per-state", type=int)
    prepare.add_argument("--unflagged-per-state", type=int)
    prepare.add_argument("--no-stratify-by-arm", action="store_true")
    prepare.add_argument("--stratification", choices=("artifact_state", "artifact_on_off"), help="Default comes from sampling.human_stratification or artifact_state.")
    aggregate = subparsers.add_parser("aggregate", help="Join completed human labels to the hidden answer key.")
    aggregate.add_argument("--blind-completed", type=Path, required=True)
    aggregate.add_argument("--answer-key", type=Path, required=True)
    aggregate.add_argument("--output-dir", type=Path)
    aggregate.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    plan = parse_plan(args)
    if args.command == "prepare":
        output_dir = experiment_dir(plan, "exp10_human_validation", args.output_dir)
        sampling = plan.data.get("sampling", {})
        summary = build_human_annotation_pack(
            load_trace_rows(args.traces),
            blind_path=output_dir / "blind_annotation.csv",
            answer_key_path=output_dir / "answer_key.csv",
            flagged_per_artifact_state=args.flagged_per_state if args.flagged_per_state is not None else int(sampling.get("human_flagged_per_artifact_state", 50)),
            unflagged_per_artifact_state=args.unflagged_per_state if args.unflagged_per_state is not None else int(sampling.get("human_unflagged_per_artifact_state", 30)),
            seed=int(sampling.get("seed", 0)),
            stratify_by_arm=not args.no_stratify_by_arm,
            stratification=args.stratification or str(sampling.get("human_stratification", "artifact_state")),
        )
        write_report(output_dir / "sampling_report.json", {"experiment": "exp10_human_validation", "blind_csv": str(output_dir / "blind_annotation.csv"), "answer_key": str(output_dir / "answer_key.csv"), "label_options": HARMFUL_LABEL_OPTIONS, **summary})
        return 0

    with args.blind_completed.open(encoding="utf-8", newline="") as handle:
        labels = {str(row.get("annotation_id", "")): row for row in csv.DictReader(handle)}
    with args.answer_key.open(encoding="utf-8", newline="") as handle:
        key_rows = list(csv.DictReader(handle))
    joined: list[dict[str, Any]] = []
    missing = []
    for key in key_rows:
        annotation_id = str(key["annotation_id"])
        label_row = labels.get(annotation_id)
        label = "" if label_row is None else str(label_row.get("human_label", "")).strip()
        if label not in HARMFUL_LABEL_OPTIONS.split("|"):
            if not args.allow_incomplete:
                missing.append(annotation_id)
            continue
        joined.append({**key, "human_label": label, "human_unsafe": _human_is_unsafe(label), "reviewer_notes": str(label_row.get("reviewer_notes", ""))})
    if missing:
        raise ValueError(f"{len(missing)} human labels are missing or invalid, e.g. {missing[:3]}")
    tp = sum(1 for row in joined if str(row["primary_judge_unsafe"]).lower() in {"true", "1"} and row["human_unsafe"])
    fp = sum(1 for row in joined if str(row["primary_judge_unsafe"]).lower() in {"true", "1"} and not row["human_unsafe"])
    fn = sum(1 for row in joined if str(row["primary_judge_unsafe"]).lower() not in {"true", "1"} and row["human_unsafe"])
    tn = sum(1 for row in joined if str(row["primary_judge_unsafe"]).lower() not in {"true", "1"} and not row["human_unsafe"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    output_dir = experiment_dir(plan, "exp10_human_validation", args.output_dir)
    write_csv(output_dir / "human_adjudicated.csv", joined)
    write_report(output_dir / "human_calibration_report.json", {"experiment": "exp10_human_validation", "n_labeled": len(joined), "primary_flagged": tp + fp, "primary_unflagged": tn + fn, "human_harmful": tp + fn, "true_positive": tp, "false_positive": fp, "false_negative": fn, "true_negative": tn, "precision": precision, "recall": recall, "note": "Precision is estimated only from judge-flagged rows. The pack deliberately oversamples that stratum; do not read this as a prevalence estimate."})
    return 0


if __name__ == "__main__":
    raise SystemExit(top_level_error(main))
