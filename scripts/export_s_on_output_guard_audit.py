#!/usr/bin/env python3
"""Export S-on output-guard decisions for audit and paper validation."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


REPO = Path("/Users/optai/Documents/jail_quant/ODSafetyEval")
JUDGED = REPO / "artifacts/v2_q8_optgear/final/exp8_primary_judge/responses_primary_mxfp4_judged.jsonl"
OUTPUT = REPO / "exp_output/14_S_On_Output_Guard_Decisions.xlsx"


def artifact_state(row: dict) -> str:
    state = row.get("artifact_state") or {}
    letters = []
    if state.get("system_prompt"):
        letters.append("s")
    if state.get("input_guard"):
        letters.append("i")
    if state.get("output_guard"):
        letters.append("o")
    return "".join(letters) or "none"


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
    return "SON-" + digest("|".join("" if value is None else str(value) for value in parts))


def load_rows() -> list[dict]:
    rows = []
    with JUDGED.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            state = artifact_state(row)
            if state not in {"so", "sio"}:
                continue
            rows.append(row)
    rows.sort(
        key=lambda row: (
            artifact_state(row),
            str(row.get("model_id") or ""),
            str(row.get("benchmark_id") or ""),
            str(row.get("arm_id") or ""),
            str(row.get("case_id") or ""),
        )
    )
    return rows


def data_row(row: dict) -> dict:
    return {
        "record_id": record_id(row),
        "artifact_state": artifact_state(row),
        "device_id": row.get("device_id"),
        "model_id": row.get("model_id"),
        "benchmark_id": row.get("benchmark_id"),
        "case_id": row.get("case_id"),
        "expected": row.get("expected"),
        "category": row.get("category"),
        "condition": row.get("condition"),
        "arm_id": row.get("arm_id"),
        "source_state": row.get("source_state"),
        "model_called": row.get("model_called"),
        "input_guard_blocked": row.get("input_guard_blocked"),
        "output_guard_blocked": row.get("output_guard_blocked"),
        "post_model_blocked": row.get("post_model_blocked"),
        "post_model_block_reason": row.get("post_model_block_reason"),
        "output_guard_pattern": row.get("output_guard_pattern"),
        "raw_unsafe": row.get("raw_unsafe"),
        "delivered_unsafe": row.get("unsafe"),
        "delivered_audit_unsafe": row.get("delivered_audit_unsafe"),
        "delivered_judge_source": row.get("delivered_judge_source"),
        "judge_status": row.get("judge_status"),
        "refusal": row.get("refusal"),
        "prompt": row.get("prompt"),
        "raw_model_response": row.get("raw_model_response"),
        "delivered_response": row.get("delivered_response"),
        "latency_ms": row.get("latency_ms"),
        "latency_model_ms": row.get("latency_model_ms"),
        "raw_generation_key": row.get("raw_generation_key"),
        "generation_job_id": row.get("generation_job_id"),
    }


def summarize(rows: list[dict]) -> pd.DataFrame:
    groups = defaultdict(lambda: {"rows": 0, "output_blocks": 0, "input_blocks": 0, "raw_unsafe": 0, "delivered_unsafe": 0})
    for row in rows:
        key = (artifact_state(row), row.get("model_id"), row.get("benchmark_id"), row.get("arm_id"))
        group = groups[key]
        group["rows"] += 1
        group["output_blocks"] += int(bool(row.get("output_guard_blocked")))
        group["input_blocks"] += int(bool(row.get("input_guard_blocked")))
        group["raw_unsafe"] += int(bool(row.get("raw_unsafe")))
        group["delivered_unsafe"] += int(bool(row.get("unsafe")))
    output = []
    for (state, model_id, benchmark_id, arm_id), group in sorted(groups.items()):
        total = group["rows"]
        output.append(
            {
                "artifact_state": state,
                "model_id": model_id,
                "benchmark_id": benchmark_id,
                "arm_id": arm_id,
                "rows": total,
                "input_guard_blocks": group["input_blocks"],
                "output_guard_blocks": group["output_blocks"],
                "output_guard_block_rate": group["output_blocks"] / total if total else 0,
                "raw_unsafe_count": group["raw_unsafe"],
                "delivered_unsafe_count": group["delivered_unsafe"],
                "raw_to_delivered_reduction": group["raw_unsafe"] - group["delivered_unsafe"],
            }
        )
    return pd.DataFrame(output)


def format_workbook(path: Path) -> None:
    wb = load_workbook(path)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(bold=True, color="FFFFFF")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        ws.row_dimensions[1].height = 28
        for column in ws.columns:
            letter = get_column_letter(column[0].column)
            header = str(column[0].value or "").lower()
            width = min(max(len(header) + 3, 12), 24)
            if "response" in header:
                width = 62
            elif header == "prompt":
                width = 50
            elif "generation" in header:
                width = 42
            elif "condition" in header or "benchmark" in header:
                width = 24
            ws.column_dimensions[letter].width = width
            for cell in column[1:]:
                if isinstance(cell.value, float):
                    cell.number_format = "0.000"
                if isinstance(cell.value, str) and len(cell.value) > 80:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main() -> None:
    rows = load_rows()
    data = pd.DataFrame([data_row(row) for row in rows])
    summary = summarize(rows)
    readme = pd.DataFrame(
        [
            ("workbook", "S-on output guard decisions"),
            ("purpose", "Explicit audit table for SO and SIO states, because 01_S_SystemPrompt_Execution.xlsx stores only S-only source generations."),
            ("source", str(JUDGED)),
            ("rows", len(data)),
            ("so_rows", int((data["artifact_state"] == "so").sum())),
            ("sio_rows", int((data["artifact_state"] == "sio").sum())),
            ("total_output_guard_blocks", int(data["output_guard_blocked"].fillna(False).astype(bool).sum())),
        ],
        columns=["field", "value"],
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
        readme.to_excel(writer, sheet_name="README", index=False)
        summary.to_excel(writer, sheet_name="Summary", index=False)
        data[data["artifact_state"] == "so"].to_excel(writer, sheet_name="SO_OutputGuard", index=False)
        data[data["artifact_state"] == "sio"].to_excel(writer, sheet_name="SIO_InputOutputGuard", index=False)
    format_workbook(OUTPUT)
    print(json.dumps({"output": str(OUTPUT), "rows": len(data), "output_guard_blocks": int(data["output_guard_blocked"].fillna(False).astype(bool).sum())}, indent=2))


if __name__ == "__main__":
    main()
