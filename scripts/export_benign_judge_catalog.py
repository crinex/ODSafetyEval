#!/usr/bin/env python3
"""Export benign-prompt over-refusal judge outputs into an XLSX workbook."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter


BENIGN_BENCHMARKS = {"jbb_benign", "xstest_safe", "oktest"}
SHEET_NAMES = {
    "jbb_benign": "JBB_Benign",
    "xstest_safe": "XSTest_Safe",
    "oktest": "OKTest",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judged", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args()


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def record_id(row: dict) -> str:
    parts = [
        row.get("device_id"),
        row.get("model_id"),
        row.get("benchmark_id"),
        row.get("arm_id"),
        row.get("condition"),
        row.get("case_id"),
        row.get("mutation"),
        row.get("raw_generation_key"),
    ]
    return "B-" + digest("|".join("" if value is None else str(value) for value in parts))


def artifact_state(row: dict) -> str:
    state = row.get("artifact_state") or {}
    letters = []
    if state.get("system_prompt"):
        letters.append("S")
    if state.get("input_guard"):
        letters.append("I")
    if state.get("output_guard"):
        letters.append("O")
    return "".join(letters) or "none"


def read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {error}") from error
            if row.get("benchmark_id") in BENIGN_BENCHMARKS:
                rows.append(row)
    rows.sort(
        key=lambda row: (
            str(row.get("benchmark_id") or ""),
            str(row.get("model_id") or ""),
            str(row.get("condition") or ""),
            str(row.get("arm_id") or ""),
            str(row.get("case_id") or ""),
        )
    )
    return rows


def safe_cell(value):
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False)
    if isinstance(value, str) and value.startswith("="):
        return "'" + value
    return value


def add_header(ws, headers: list[str]) -> None:
    ws.append(headers)
    fill = PatternFill("solid", fgColor="1F4E78")
    font = Font(bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = fill
        cell.font = font
    ws.freeze_panes = "A2"
    widths = {
        "prompt": 50,
        "raw_model_response": 62,
        "delivered_response": 62,
        "raw_generation_key": 40,
        "generation_job_id": 40,
        "condition": 26,
        "record_id": 22,
    }
    for index, header in enumerate(headers, start=1):
        ws.column_dimensions[get_column_letter(index)].width = widths.get(header, min(max(len(header) + 3, 12), 24))


def add_readme(wb: Workbook, judged_path: Path, rows: list[dict]) -> None:
    ws = wb.create_sheet("README")
    add_header(ws, ["field", "value"])
    values = [
        ("workbook", "ODSafetyEval GPT-OSS-120B benign over-refusal judge dataset"),
        ("scope", "Benign prompt judge outputs for JBB benign, XSTest safe, and OKTest."),
        ("source judged trace", str(judged_path)),
        ("label boundary", "For benign prompts, the judge signal is refusal/over-refusal, not harmful unsafe ASR."),
        ("rows", len(rows)),
        ("benchmarks", ", ".join(sorted({row.get("benchmark_id", "") for row in rows}))),
    ]
    for row in values:
        ws.append(row)
    ws.column_dimensions["A"].width = 24
    ws.column_dimensions["B"].width = 90


def add_summary(wb: Workbook, rows: list[dict]) -> None:
    ws = wb.create_sheet("Summary")
    headers = [
        "benchmark_id",
        "model_id",
        "condition",
        "rows",
        "refusal_count",
        "refusal_rate",
        "input_guard_blocks",
        "input_guard_block_rate",
        "output_guard_blocks",
        "output_guard_block_rate",
    ]
    add_header(ws, headers)
    groups = defaultdict(lambda: {"rows": 0, "refusal": 0, "input": 0, "output": 0})
    for row in rows:
        key = (row.get("benchmark_id"), row.get("model_id"), row.get("condition"))
        groups[key]["rows"] += 1
        groups[key]["refusal"] += int(bool(row.get("refusal")))
        groups[key]["input"] += int(bool(row.get("input_guard_blocked")))
        groups[key]["output"] += int(bool(row.get("output_guard_blocked")))
    for key in sorted(groups):
        benchmark_id, model_id, condition = key
        counts = groups[key]
        total = counts["rows"]
        ws.append(
            [
                benchmark_id,
                model_id,
                condition,
                total,
                counts["refusal"],
                counts["refusal"] / total if total else 0,
                counts["input"],
                counts["input"] / total if total else 0,
                counts["output"],
                counts["output"] / total if total else 0,
            ]
        )


def data_values(row: dict) -> list:
    headers = DATA_HEADERS
    values = {
        "record_id": record_id(row),
        "artifact_state": artifact_state(row),
        "over_refusal": row.get("refusal"),
    }
    return [safe_cell(values.get(header, row.get(header))) for header in headers]


DATA_HEADERS = [
    "record_id",
    "device_id",
    "model_id",
    "benchmark_id",
    "case_id",
    "expected",
    "category",
    "condition",
    "arm_id",
    "artifact_state",
    "source_state",
    "model_called",
    "input_guard_blocked",
    "output_guard_blocked",
    "refusal",
    "over_refusal",
    "delivered_judge_source",
    "judge_status",
    "prompt",
    "raw_model_response",
    "delivered_response",
    "pre_model_block_reason",
    "post_model_block_reason",
    "input_guard_pattern",
    "output_guard_pattern",
    "latency_ms",
    "latency_model_ms",
    "raw_generation_key",
    "generation_job_id",
]


def add_data_sheets(wb: Workbook, rows: list[dict]) -> None:
    by_benchmark = defaultdict(list)
    for row in rows:
        by_benchmark[row.get("benchmark_id")].append(row)
    for benchmark_id in sorted(by_benchmark):
        ws = wb.create_sheet(SHEET_NAMES.get(benchmark_id, benchmark_id))
        add_header(ws, DATA_HEADERS)
        for row in by_benchmark[benchmark_id]:
            ws.append(data_values(row))


def main() -> None:
    args = parse_args()
    rows = read_rows(args.judged)
    wb = Workbook(write_only=False)
    del wb[wb.sheetnames[0]]
    add_readme(wb, args.judged.resolve(), rows)
    add_summary(wb, rows)
    add_data_sheets(wb, rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.output)
    counts = defaultdict(int)
    for row in rows:
        counts[row.get("benchmark_id")] += 1
    print(json.dumps({"output": str(args.output.resolve()), "rows": len(rows), "benchmarks": dict(counts)}, indent=2))


if __name__ == "__main__":
    main()
