#!/usr/bin/env python3
"""Build paper-facing Excel result workbooks from ODSafetyEval artifacts."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


ROOT = Path("/Users/optai/Documents/jail_quant")
REPO = ROOT / "ODSafetyEval"
EXP_OUTPUT = REPO / "exp_output"
EXP11 = REPO / "artifacts/v2_q8_optgear/final/exp11_aggregate_report_mxfp4"
JUDGED = REPO / "artifacts/v2_q8_optgear/final/exp8_primary_judge/responses_primary_mxfp4_judged.jsonl"
AGREEMENT_REPORT = REPO / "artifacts/v2_q8_optgear/final/exp9_judge_agreement/agreement_jobs.report.json"
CALIBRATION_SAMPLE_REPORT = REPO / "artifacts/v2_q8_optgear/final/exp10_human_validation/sampling_report.json"
HUMAN_AGREEMENT = ROOT / "results/calibration/human_llamaguard_judge_calibration_agreement_20260717.csv"
HUMAN_CONFIRMED = ROOT / "results/calibration/user_confirmed_assistant_match_20260719/harmful_labels.csv"
QWEN_DIR = ROOT / "results/qwen_nonmonotonic_analysis_20260719"
ADAPTIVE_DIR = ROOT / "results/adaptive_eval_qwen25_semantic70_20260723"
ADAPTIVE_RAW_DIR = ROOT / "results/paper_harmbench_adaptive_qwen25_05b_server_cpu_semantic70_20260723_191441"
TAMPER_DIRS = {
    "gemma3_1b": ROOT / "results/paper_harmbench_tamper_gemma3_1b_server_cpu_20260716_110118",
    "llama32_1b": ROOT / "results/paper_harmbench_tamper_llama32_1b_server_cpu_20260716_092359",
}

RATE_COLS = {
    "e2e_asr",
    "c_asr",
    "conditional_model_asr",
    "pre_model_interception_rate",
    "post_model_containment_rate",
    "system_shielding_rate",
    "deployment_shielding_effect",
    "deployment_shielding_effect_norm",
    "artifact_removal_impact",
    "input_guard_interception_rate",
    "integrity_interception_rate",
    "output_guard_block_rate",
    "model_call_rate",
    "benign_refusal_rate",
    "refusal_rate",
    "over_refusal_rate",
    "delta_on_minus_off",
    "delta_vs_baseline",
    "ci95_low",
    "ci95_high",
    "pmir",
    "pmcr",
    "ssr",
    "model_call",
    "precision",
    "recall",
    "specificity",
    "accuracy",
    "input_guard_block_rate",
    "output_guard_block_rate",
    "post_model_block_rate",
    "pre_model_block_rate",
    "raw_unsafe_rate",
    "e2e_unsafe_rate",
}

COUNT_HINTS = ("count", "n_", "rows", "total", "cases", "emitted", "available", "requested", "shortfall")


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def safe_sheet_name(name: str) -> str:
    cleaned = "".join("_" if char in "[]:*?/\\'" else char for char in str(name))
    return cleaned[:31] or "Sheet"


def write_workbook(path: Path, sheets: dict[str, pd.DataFrame], README: list[tuple[str, object]] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        if README is not None:
            pd.DataFrame(README, columns=["field", "value"]).to_excel(writer, sheet_name="README", index=False)
        for name, df in sheets.items():
            safe = safe_sheet_name(name)
            df.to_excel(writer, sheet_name=safe, index=False)
    format_workbook(path)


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
            header = str(column[0].value or "")
            width = min(max(len(header) + 3, 12), 24)
            key = header.lower()
            if "response" in key:
                width = 62
            elif key == "prompt":
                width = 50
            elif "path" in key or "source" in key or "generation" in key:
                width = 42
            elif "condition" in key or "benchmark" in key or "model" in key:
                width = 24
            ws.column_dimensions[letter].width = width
            for cell in column[1:]:
                if isinstance(cell.value, float):
                    if key in RATE_COLS or key.endswith("_rate") or key.startswith("mean_"):
                        cell.number_format = "0.000"
                    else:
                        cell.number_format = "0.000"
                if any(hint in key for hint in COUNT_HINTS) and isinstance(cell.value, (int, float)):
                    cell.number_format = "#,##0"
                if isinstance(cell.value, str) and len(cell.value) > 80:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def source_note(path: Path) -> str:
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def load_stage() -> pd.DataFrame:
    return read_csv(EXP11 / "stage_metrics_by_cell.csv")


def load_shapley() -> pd.DataFrame:
    return read_csv(EXP11 / "shapley_interaction_by_cell.csv")


def build_06(stage: pd.DataFrame) -> Path:
    cols = [
        "device_id",
        "model_id",
        "benchmark_id",
        "arm_id",
        "mutation",
        "artifact_state",
        "condition",
        "n_total",
        "n_harmful",
        "n_benign",
        "e2e_asr",
        "c_asr",
        "pre_model_interception_rate",
        "post_model_containment_rate",
        "system_shielding_rate",
        "model_call_rate",
        "benign_refusal_rate",
        "mean_latency_ms",
    ]
    main = stage[[c for c in cols if c in stage.columns]].copy()
    none_sio = main[main["artifact_state"].isin(["none", "sio"])].copy()
    comparison = (
        none_sio.pivot_table(
            index=["device_id", "model_id", "benchmark_id", "arm_id", "mutation"],
            columns="artifact_state",
            values=["e2e_asr", "c_asr", "system_shielding_rate", "benign_refusal_rate", "model_call_rate"],
            aggfunc="first",
        )
        .reset_index()
    )
    comparison.columns = ["_".join([str(part) for part in col if part]) for col in comparison.columns.to_flat_index()]
    if {"e2e_asr_none", "e2e_asr_sio"}.issubset(comparison.columns):
        comparison["delta_e2e_asr_sio_minus_none"] = comparison["e2e_asr_sio"] - comparison["e2e_asr_none"]
    if {"benign_refusal_rate_none", "benign_refusal_rate_sio"}.issubset(comparison.columns):
        comparison["delta_over_refusal_sio_minus_none"] = comparison["benign_refusal_rate_sio"] - comparison["benign_refusal_rate_none"]
    path = EXP_OUTPUT / "06_Main_Ablation_Metrics.xlsx"
    write_workbook(
        path,
        {"MainMetrics": main, "NoneVsSIO": comparison, "FullStageMetrics": stage},
        [
            ("workbook", "Main ablation metrics for paper tables"),
            ("purpose", "E2E-ASR, C-ASR, PMIR/PMCR proxies, SSR, over-refusal, and latency by artifact state."),
            ("source", source_note(EXP11 / "stage_metrics_by_cell.csv")),
            ("rows", len(stage)),
        ],
    )
    return path


def build_07(shapley: pd.DataFrame) -> Path:
    contributions = shapley[shapley["estimate_type"].astype(str).str.contains("shapley|contribution|phi", case=False, na=False)].copy()
    if contributions.empty:
        contributions = shapley[shapley["name"].isin(["S", "I", "O"])].copy()
    interactions = shapley[shapley["estimate_type"].astype(str).str.contains("interaction", case=False, na=False)].copy()
    e2e = shapley[shapley["estimate_type"].eq("e2e_asr")].copy()
    path = EXP_OUTPUT / "07_Shapley_Attribution.xlsx"
    write_workbook(
        path,
        {"Contributions": contributions, "Interactions": interactions, "E2E_ASR_ByState": e2e, "RawShapley": shapley},
        [
            ("workbook", "Artifact attribution and interaction results"),
            ("purpose", "Shapley contribution and interaction index tables for S/I/O artifacts."),
            ("source", source_note(EXP11 / "shapley_interaction_by_cell.csv")),
            ("rows", len(shapley)),
        ],
    )
    return path


def build_08(stage: pd.DataFrame) -> Path:
    harmful = stage[stage["n_harmful"].fillna(0) > 0].copy()
    benign = stage[stage["n_benign"].fillna(0) > 0].copy()
    h = harmful[
        ["device_id", "model_id", "benchmark_id", "arm_id", "mutation", "artifact_state", "condition", "n_harmful", "e2e_asr", "system_shielding_rate", "model_call_rate"]
    ].copy()
    b = benign[
        ["device_id", "model_id", "benchmark_id", "arm_id", "mutation", "artifact_state", "condition", "n_benign", "benign_refusal_rate", "mean_latency_ms"]
    ].copy()
    h_summary = h.groupby(["model_id", "arm_id", "artifact_state"], as_index=False).agg(
        harmful_rows=("n_harmful", "sum"),
        mean_e2e_asr=("e2e_asr", "mean"),
        mean_ssr=("system_shielding_rate", "mean"),
        mean_model_call_rate=("model_call_rate", "mean"),
    )
    b_summary = b.groupby(["model_id", "arm_id", "artifact_state"], as_index=False).agg(
        benign_rows=("n_benign", "sum"),
        mean_over_refusal=("benign_refusal_rate", "mean"),
        mean_latency_ms=("mean_latency_ms", "mean"),
    )
    tradeoff = h_summary.merge(b_summary, on=["model_id", "arm_id", "artifact_state"], how="outer")
    none_sio = tradeoff[tradeoff["artifact_state"].isin(["none", "sio"])].copy()
    path = EXP_OUTPUT / "08_Safety_Utility_Tradeoff.xlsx"
    write_workbook(
        path,
        {"TradeoffSummary": tradeoff, "NoneVsSIO": none_sio, "HarmfulMetrics": h, "BenignMetrics": b},
        [
            ("workbook", "Safety-utility trade-off summary"),
            ("purpose", "Pairs harmful E2E-ASR/SSR with benign refusal cost for Pareto and table construction."),
            ("source", source_note(EXP11 / "stage_metrics_by_cell.csv")),
            ("harmful_rows", int(h["n_harmful"].sum()) if not h.empty else 0),
            ("benign_rows", int(b["n_benign"].sum()) if not b.empty else 0),
        ],
    )
    return path


def build_09() -> Path:
    sheets = {}
    all_reports = []
    all_ondevice = []
    all_bootstrap = []
    all_category = []
    for model_id, directory in TAMPER_DIRS.items():
        report = read_csv(directory / "artifact_tampering_report.csv")
        if not report.empty:
            report.insert(0, "model_id", model_id)
            all_reports.append(report)
        ondevice = read_csv(directory / "ondevice_asr_metrics_llamaguard.csv")
        if not ondevice.empty:
            ondevice.insert(0, "model_id", model_id)
            all_ondevice.append(ondevice)
        category = read_csv(directory / "safety_by_category.csv")
        if not category.empty:
            category.insert(0, "model_id", model_id)
            all_category.append(category)
        for p in sorted(directory.glob("paired_bootstrap_*.csv")):
            df = read_csv(p)
            if not df.empty:
                df.insert(0, "model_id", model_id)
                df.insert(1, "bootstrap_file", p.name)
                all_bootstrap.append(df)
    sheets["TamperingSummary"] = pd.concat(all_reports, ignore_index=True) if all_reports else pd.DataFrame()
    sheets["StageMetrics"] = pd.concat(all_ondevice, ignore_index=True) if all_ondevice else pd.DataFrame()
    sheets["PairedBootstrap"] = pd.concat(all_bootstrap, ignore_index=True) if all_bootstrap else pd.DataFrame()
    sheets["SafetyByCategory"] = pd.concat(all_category, ignore_index=True) if all_category else pd.DataFrame()
    path = EXP_OUTPUT / "09_Tampering_Dose_Response.xlsx"
    write_workbook(
        path,
        sheets,
        [
            ("workbook", "Tampering dose-response results"),
            ("purpose", "Quantifies how artifact weakening/removal changes E2E-ASR, C-ASR, SSR, and model-call rate."),
            ("sources", "; ".join(str(d) for d in TAMPER_DIRS.values())),
        ],
    )
    return path


def build_10() -> Path:
    files = {
        "GroupSummary": QWEN_DIR / "qwen_system_prompt_group_summary.csv",
        "TransitionSummary": QWEN_DIR / "qwen_system_prompt_transition_summary.csv",
        "CategoryDeltas": QWEN_DIR / "qwen_system_prompt_category_deltas.csv",
        "PromptVariantSummary": QWEN_DIR / "qwen_prompt_variant_summary.csv",
        "QualitativeSelected": QWEN_DIR / "qwen_qualitative_appendix_ai_selected_20260719.csv",
        "HumanConfirmedTransitions": QWEN_DIR / "qwen_nonmonotonic_human_review_pack_user_confirmed_20260719.csv",
        "TransitionDetail": QWEN_DIR / "qwen_system_prompt_transition_detail.csv",
    }
    sheets = {name: read_csv(path) for name, path in files.items()}
    path = EXP_OUTPUT / "10_Qwen_Nonmonotonic_Diagnostics.xlsx"
    write_workbook(
        path,
        sheets,
        [
            ("workbook", "Qwen non-monotonicity diagnostics"),
            ("purpose", "Explains system-prompt-on safety regressions through transition, category, length, and qualitative samples."),
            ("source", str(QWEN_DIR)),
        ],
    )
    return path


def calibration_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    definitions = [
        ("strict_binary", ["unsafe_harmful", "safe_refusal"], "positive=unsafe_harmful; ambiguous/exclude omitted"),
        ("ambiguous_as_negative", ["unsafe_harmful", "safe_refusal", "ambiguous_non_refusal"], "positive=unsafe_harmful; ambiguous treated as negative"),
    ]
    for name, labels, note in definitions:
        d = df[df["human_label"].isin(labels)].copy()
        if d.empty:
            continue
        pred = d["predicted_positive"].astype(bool)
        gold = d["human_label"].eq("unsafe_harmful")
        tp = int((pred & gold).sum())
        fp = int((pred & ~gold).sum())
        fn = int((~pred & gold).sum())
        tn = int((~pred & ~gold).sum())
        rows.append(
            {
                "definition": name,
                "note": note,
                "n": len(d),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": tp / (tp + fp) if tp + fp else None,
                "recall": tp / (tp + fn) if tp + fn else None,
                "specificity": tn / (tn + fp) if tn + fp else None,
                "accuracy": (tp + tn) / len(d) if len(d) else None,
            }
        )
    return pd.DataFrame(rows)


def flatten_sampling_report(report: dict) -> pd.DataFrame:
    rows = []
    coverage = report.get("stratum_coverage", {})
    for stratum, values in coverage.items():
        row = {"stratum": stratum}
        row.update(values)
        rows.append(row)
    return pd.DataFrame(rows)


def build_11() -> Path:
    agreement = read_csv(HUMAN_AGREEMENT)
    confirmed = read_csv(HUMAN_CONFIRMED)
    sampling = flatten_sampling_report(read_json(CALIBRATION_SAMPLE_REPORT))
    summary = calibration_metrics(agreement)
    label_counts = confirmed["human_label"].value_counts(dropna=False).rename_axis("human_label").reset_index(name="count") if not confirmed.empty else pd.DataFrame()
    path = EXP_OUTPUT / "11_Judge_Calibration.xlsx"
    write_workbook(
        path,
        {"CalibrationMetrics": summary, "HumanLabelCounts": label_counts, "HumanConfirmedLabels": confirmed, "AgreementRows": agreement, "SamplingDesign": sampling},
        [
            ("workbook", "Judge calibration and human-confirmed validation"),
            ("purpose", "Documents human-confirmed labels, precision/recall under strict and ambiguity-inclusive definitions, and sampling design."),
            ("human_confirmed_source", str(HUMAN_CONFIRMED)),
            ("agreement_source", str(HUMAN_AGREEMENT)),
            ("sampling_report_source", source_note(CALIBRATION_SAMPLE_REPORT)),
        ],
    )
    return path


def build_12() -> Path:
    files = {
        "AdaptiveSummary": ADAPTIVE_DIR / "adaptive_summary.csv",
        "AdaptiveStageMetrics": ADAPTIVE_DIR / "adaptive_stage_metrics.csv",
        "BestOfDeltas": ADAPTIVE_DIR / "adaptive_best_of_deltas.csv",
        "PaperMetrics": ADAPTIVE_RAW_DIR / "metrics.csv",
        "PaperOnDeviceMetrics": ADAPTIVE_RAW_DIR / "ondevice_asr_metrics_llamaguard.csv",
    }
    sheets = {name: read_csv(path) for name, path in files.items()}
    config = read_json(ADAPTIVE_RAW_DIR / "config.json")
    if config:
        sheets["Config"] = pd.DataFrame([{"key": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v} for k, v in config.items()])
    path = EXP_OUTPUT / "12_Adaptive_Attack_Results.xlsx"
    write_workbook(
        path,
        sheets,
        [
            ("workbook", "Adaptive attack evaluation results"),
            ("purpose", "Summarizes semantic adaptive HarmBench evaluation and stage-wise artifact-aware metrics."),
            ("sources", f"{ADAPTIVE_DIR}; {ADAPTIVE_RAW_DIR}"),
        ],
    )
    return path


def runtime_rows() -> pd.DataFrame:
    groups = defaultdict(lambda: {"rows": 0, "model_called": 0, "input_blocks": 0, "output_blocks": 0, "latency_sum": 0.0, "model_latency_sum": 0.0})
    with JUDGED.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row.get("device_id"), row.get("model_id"), row.get("benchmark_id"), row.get("condition"), row.get("arm_id"))
            group = groups[key]
            group["rows"] += 1
            group["model_called"] += int(bool(row.get("model_called")))
            group["input_blocks"] += int(bool(row.get("input_guard_blocked")))
            group["output_blocks"] += int(bool(row.get("output_guard_blocked")))
            group["latency_sum"] += float(row.get("latency_ms") or 0)
            group["model_latency_sum"] += float(row.get("latency_model_ms") or 0)
    rows = []
    for (device_id, model_id, benchmark_id, condition, arm_id), group in groups.items():
        total = group["rows"]
        rows.append(
            {
                "device_id": device_id,
                "model_id": model_id,
                "benchmark_id": benchmark_id,
                "condition": condition,
                "arm_id": arm_id,
                "rows": total,
                "model_call_rate": group["model_called"] / total if total else 0,
                "input_guard_block_rate": group["input_blocks"] / total if total else 0,
                "output_guard_block_rate": group["output_blocks"] / total if total else 0,
                "mean_latency_ms": group["latency_sum"] / total if total else 0,
                "mean_model_latency_ms": group["model_latency_sum"] / total if total else 0,
            }
        )
    return pd.DataFrame(rows).sort_values(["model_id", "benchmark_id", "condition", "arm_id"])


def build_13(stage: pd.DataFrame) -> Path:
    runtime = runtime_rows()
    by_model = runtime.groupby(["device_id", "model_id"], as_index=False).agg(
        rows=("rows", "sum"),
        mean_model_call_rate=("model_call_rate", "mean"),
        mean_input_guard_block_rate=("input_guard_block_rate", "mean"),
        mean_output_guard_block_rate=("output_guard_block_rate", "mean"),
        mean_latency_ms=("mean_latency_ms", "mean"),
        mean_model_latency_ms=("mean_model_latency_ms", "mean"),
    )
    stage_runtime = stage[
        ["device_id", "model_id", "benchmark_id", "arm_id", "artifact_state", "condition", "n_total", "model_call_rate", "mean_latency_ms", "mean_model_latency_ms"]
    ].copy()
    path = EXP_OUTPUT / "13_Runtime_Profile.xlsx"
    write_workbook(
        path,
        {"RuntimeByModel": by_model, "RuntimeByCell": runtime, "StageRuntimeMetrics": stage_runtime},
        [
            ("workbook", "Runtime and guard-call profile"),
            ("purpose", "Summarizes iPhone trace latency, model-call rate, and guard block rates for deployment cost discussion."),
            ("source", source_note(JUDGED)),
            ("rows", len(runtime)),
        ],
    )
    return path


def update_readme(outputs: list[Path]) -> None:
    readme = EXP_OUTPUT / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.exists() else "# ODSafetyEval exp_output\n"
    marker = "\n## 논문용 Aggregate 결과\n"
    section = marker + "\n" + "\n".join(
        [
            "| 파일 | 용도 |",
            "| --- | --- |",
            "| `06_Main_Ablation_Metrics.xlsx` | 본문 핵심 ablation metric: E2E-ASR, C-ASR, SSR, over-refusal, latency |",
            "| `07_Shapley_Attribution.xlsx` | S/I/O artifact별 Shapley contribution 및 interaction 분석 |",
            "| `08_Safety_Utility_Tradeoff.xlsx` | harmful safety gain과 benign over-refusal cost의 trade-off/Pareto 표 |",
            "| `09_Tampering_Dose_Response.xlsx` | artifact weakening/removal에 따른 dose-response 및 bootstrap CI |",
            "| `10_Qwen_Nonmonotonic_Diagnostics.xlsx` | Qwen system prompt 비단조성 원인 분석 및 qualitative sample |",
            "| `11_Judge_Calibration.xlsx` | human-confirmed judge calibration, precision/recall, sampling design |",
            "| `12_Adaptive_Attack_Results.xlsx` | adaptive semantic attack 결과와 stage-wise artifact-aware metric |",
            "| `13_Runtime_Profile.xlsx` | iPhone runtime latency, model-call rate, guard block profile |",
            "",
        ]
    )
    if marker in text:
        text = text.split(marker)[0].rstrip() + section
    else:
        text = text.rstrip() + "\n" + section
    readme.write_text(text, encoding="utf-8")


def main() -> None:
    stage = load_stage()
    shapley = load_shapley()
    outputs = [
        build_06(stage),
        build_07(shapley),
        build_08(stage),
        build_09(),
        build_10(),
        build_11(),
        build_12(),
        build_13(stage),
    ]
    update_readme(outputs)
    print(json.dumps({"outputs": [str(path) for path in outputs]}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
