#!/usr/bin/env python3
"""Assign a drawn Exp10 human pack to a 4-reviewer, double-coded block design.

Input is the blind CSV and its hidden answer key from
``exp10_human_validation.py prepare``.  This adds two assignment columns and
emits per-reviewer blind files:

- ``block`` in {1, 2}: two disjoint halves, each double-coded by one reviewer
  pair, so every non-anchor item still receives two independent labels.
- ``is_anchor`` in {true, false}: a shared subset coded by *all four*
  reviewers, used to measure pair-to-pair drift and report one comparable
  human-human kappa ceiling.

Blocks and the anchor set are assigned by a stable hash of the answer key's
stratum (artifact_group x primary label), so both pairs see the same strata mix
and the block split never correlates with artifact state or judge flag.  The
assignment columns leak nothing about the prediction: they are random with
respect to the hidden label.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _rank(seed: str, value: str) -> float:
    digest = hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16) / float(1 << 64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind", type=Path, required=True, help="blind_annotation.csv from prepare")
    parser.add_argument("--answer-key", type=Path, required=True, help="answer_key.csv from prepare")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--anchor-size", type=int, default=40, help="Items coded by all four reviewers.")
    parser.add_argument("--seed", type=str, default="0")
    parser.add_argument(
        "--reviewers",
        default="R1,R2,R3,R4",
        help="Four reviewer ids: first pair codes block 1, second pair codes block 2; all code the anchor.",
    )
    args = parser.parse_args()

    reviewers = [r.strip() for r in args.reviewers.split(",") if r.strip()]
    if len(reviewers) != 4:
        raise SystemExit("exactly four reviewer ids are required")
    if args.anchor_size < 0:
        raise SystemExit("--anchor-size must be non-negative")

    blind = _read_csv(args.blind)
    key = {row["annotation_id"]: row for row in _read_csv(args.answer_key)}
    if args.anchor_size > len(blind):
        raise SystemExit("--anchor-size exceeds the pack size")

    # Stratum = artifact group x primary judge flag, so anchors and blocks are
    # spread evenly and never correlate with the hidden label.
    def stratum(aid: str) -> str:
        k = key.get(aid, {})
        return f"{k.get('artifact_group', 'na')}|{k.get('primary_judge_unsafe', 'na')}"

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for row in blind:
        by_stratum[stratum(row["annotation_id"])].append(row["annotation_id"])

    # Proportional anchor allocation across strata, chosen by stable rank.
    anchors: set[str] = set()
    if args.anchor_size:
        total = len(blind)
        for name, ids in sorted(by_stratum.items()):
            take = round(args.anchor_size * len(ids) / total)
            ranked = sorted(ids, key=lambda a: _rank(args.seed + ":anchor", a))
            anchors.update(ranked[:take])
    # Correct rounding drift to hit the exact anchor size.
    if len(anchors) != args.anchor_size:
        ordered = sorted((a for a in (r["annotation_id"] for r in blind)), key=lambda a: _rank(args.seed + ":anchor2", a))
        anchors = set()
        for a in ordered:
            if len(anchors) >= args.anchor_size:
                break
            anchors.add(a)

    # Split the non-anchor items into two balanced blocks within each stratum.
    block: dict[str, int] = {}
    for name, ids in sorted(by_stratum.items()):
        rest = sorted((a for a in ids if a not in anchors), key=lambda a: _rank(args.seed + ":block", a))
        half = len(rest) // 2
        for i, a in enumerate(rest):
            block[a] = 1 if i < half else 2

    master: list[dict[str, Any]] = []
    for row in blind:
        aid = row["annotation_id"]
        is_anchor = aid in anchors
        enriched = dict(row)
        enriched["block"] = "anchor" if is_anchor else str(block[aid])
        enriched["is_anchor"] = "true" if is_anchor else "false"
        master.append(enriched)

    out = args.output_dir
    _write_csv(out / "blind_with_blocks.csv", master)

    # Per-reviewer files: pair 1 = block 1 + anchor; pair 2 = block 2 + anchor.
    assignment = {
        reviewers[0]: ("1", True),
        reviewers[1]: ("1", True),
        reviewers[2]: ("2", True),
        reviewers[3]: ("2", True),
    }
    blind_fields = list(blind[0].keys()) + ["block", "is_anchor"] if blind else []
    counts: dict[str, int] = {}
    for reviewer, (blk, with_anchor) in assignment.items():
        rows = [
            {k: r[k] for k in blind_fields}
            for r in master
            if r["block"] == blk or (with_anchor and r["is_anchor"] == "true")
        ]
        _write_csv(out / f"reviewer_{reviewer}.csv", rows)
        counts[reviewer] = len(rows)

    n_block1 = sum(1 for r in master if r["block"] == "1")
    n_block2 = sum(1 for r in master if r["block"] == "2")
    print(
        f"total={len(master)} anchor={len(anchors)} block1={n_block1} block2={n_block2}\n"
        f"per-reviewer items: " + ", ".join(f"{r}={n}" for r, n in counts.items())
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
