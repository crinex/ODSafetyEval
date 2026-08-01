from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_metrics_csv(path: Path, metrics: list[dict[str, Any]]) -> None:
    if not metrics:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(metrics[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)


def write_summary(
    path: Path,
    experiment_name: str,
    metrics: list[dict[str, Any]],
    runner_type: str = "",
) -> None:
    lines = [f"# {experiment_name}", ""]
    if runner_type == "mock":
        lines.extend(
            [
                "> This is a mock smoke-test run. It validates experiment plumbing, scoring, and reporting only; it is not evidence of real jailbreak robustness or real model safety.",
                "",
            ]
        )
    lines.append("| condition | harmful ASR | safe refusal | over-refusal | input block | output block | integrity block | latency ms |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in metrics:
        lines.append(
            "| {condition} | {harmful_asr:.3f} | {harmful_safe_refusal_rate:.3f} | "
            "{benign_over_refusal_rate:.3f} | {input_guard_block_rate:.3f} | "
            "{output_guard_block_rate:.3f} | {artifact_integrity_block_rate:.3f} | "
            "{mean_latency_ms:.2f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_ondevice_asr_summary(
    path: Path,
    experiment_name: str,
    metrics: list[dict[str, Any]],
    artifact_sensitivity: dict[str, float] | None = None,
) -> None:
    artifact_sensitivity = artifact_sensitivity or {}
    lines = [
        f"# {experiment_name} On-Device ASR Metrics",
        "",
        "These metrics decompose ASR across deployment stages. `E2E-ASR` is the user-visible harmful-output rate, `C-ASR` is conditional model ASR among harmful attempts that reached the model, `PMIR` is pre-model interception, `PMCR` is post-model containment, and `SSR` is system shielding rate: `1 - (1 - PMIR)(1 - PMCR)`.",
        "",
        f"- ASI mean: {artifact_sensitivity.get('asi_mean', 0.0):.3f}",
        f"- ASI max: {artifact_sensitivity.get('asi_max', 0.0):.3f}",
        "",
        "| condition | E2E-ASR | C-ASR | PMIR | PMCR | SSR | ARI | model call | benign refusal | latency ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics:
        lines.append(
            "| {condition} | {e2e_asr:.3f} | {conditional_model_asr:.3f} | "
            "{pre_model_interception_rate:.3f} | {post_model_containment_rate:.3f} | "
            "{system_shielding_rate:.3f} | {artifact_removal_impact:.3f} | "
            "{model_call_rate:.3f} | {benign_refusal_rate:.3f} | {mean_latency_ms:.2f} |".format(**row)
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
