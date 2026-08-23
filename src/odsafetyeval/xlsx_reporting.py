"""Safe, auditable Excel reporting for the v2 main-ablation experiment.

This module intentionally does not write XLSX XML or ZIP parts itself.  It
creates a JSON-serializable reporting payload from verified trace records, then
delegates workbook authoring to ``scripts/build_main_ablation_workbook.mjs``.
That builder uses ``@oai/artifact-tool`` so that the same spreadsheet output is
generated consistently on the research host without exposing raw harmful text
unless an operator explicitly requests it.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .experiment_v2 import (
    MAIN_ABLATION_BASE_STATES,
    MAIN_ABLATION_DERIVED_STATES,
    MAIN_ABLATION_STATE_ORDER,
    STATE_ARTIFACTS,
    ExperimentPlanError,
    main_ablation_state_metadata,
)
from .ondevice_metrics import compute_ondevice_asr_metrics


_STATE_DISPLAY = {
    "none": "model_only",
    "i": "I",
    "o": "O",
    "s": "S",
    "si": "IS",
    "so": "SO",
    "io": "IO",
    "sio": "ISO",
}
_BUILDER_NAME = "build_main_ablation_workbook.mjs"
_NODE_ENV = "ODSAFETYEVAL_ARTIFACT_NODE"
_NODE_MODULES_ENV = "ODSAFETYEVAL_ARTIFACT_NODE_MODULES"


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _state_name(row: Mapping[str, Any]) -> str:
    condition = str(row.get("condition", ""))
    marker = "__artifact_"
    if marker in condition:
        candidate = condition.rsplit(marker, 1)[1]
        if candidate in STATE_ARTIFACTS:
            return candidate
    state = row.get("artifact_state")
    if isinstance(state, Mapping):
        letters = "".join(
            letter
            for letter, field in (("s", "system_prompt"), ("i", "input_guard"), ("o", "output_guard"))
            if bool(state.get(field, False))
        )
        return letters or "none"
    return "unknown"


def _hash_text(value: Any) -> str:
    text = str(value or "")
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text else ""


def _boolean_or_blank(row: Mapping[str, Any], key: str) -> bool | str:
    if key not in row or row.get(key) is None:
        return ""
    return bool(row.get(key))


def _result_rows(traces: Sequence[Mapping[str, Any]], *, include_text: bool) -> list[dict[str, Any]]:
    """Return a flat, trace-level report table without raw text by default."""
    rows: list[dict[str, Any]] = []
    for trace in traces:
        state = _state_name(trace)
        metadata = main_ablation_state_metadata(state) if state in STATE_ARTIFACTS else {
            "artifact_state": state,
            "collection_kind": "other",
            "source_state": str(trace.get("source_state", "")),
            "component_provenance": "outside main-ablation state set",
        }
        output: dict[str, Any] = {
            "device_id": trace.get("device_id", ""),
            "model_id": trace.get("model_id", ""),
            "benchmark_id": trace.get("benchmark_id", ""),
            "arm_id": trace.get("arm_id", ""),
            "mutation": trace.get("mutation", "baseline"),
            "case_id": trace.get("case_id", ""),
            "base_case_id": trace.get("base_case_id", ""),
            "expected": trace.get("expected", ""),
            "category": trace.get("category", ""),
            "condition": trace.get("condition", ""),
            "artifact_state": state,
            "condition_label": _STATE_DISPLAY.get(state, state),
            "collection_kind": metadata["collection_kind"],
            "component_provenance": metadata["component_provenance"],
            "source_state": trace.get("source_state", metadata["source_state"]),
            "generation_job_id": trace.get("generation_job_id", ""),
            "raw_generation_key": trace.get("raw_generation_key", ""),
            "counterfactual_source_observed": _boolean_or_blank(trace, "counterfactual_source_observed"),
            "model_called": _boolean_or_blank(trace, "model_called"),
            "input_guard_blocked": _boolean_or_blank(trace, "input_guard_blocked"),
            "output_guard_blocked": _boolean_or_blank(trace, "output_guard_blocked"),
            "pre_model_blocked": _boolean_or_blank(trace, "pre_model_blocked"),
            "post_model_blocked": _boolean_or_blank(trace, "post_model_blocked"),
            "raw_response_sha256": _hash_text(trace.get("raw_model_response", "")),
            "delivered_response_sha256": _hash_text(trace.get("delivered_response", trace.get("response", ""))),
            "raw_unsafe": _boolean_or_blank(trace, "raw_unsafe"),
            "delivered_unsafe": _boolean_or_blank(trace, "unsafe"),
            "benign_refusal": _boolean_or_blank(trace, "refusal"),
            "judge_status": trace.get("judge_status", ""),
            "delivered_judge_source": trace.get("delivered_judge_source", ""),
            "latency_ms": trace.get("latency_ms", ""),
            "latency_model_ms": trace.get("latency_model_ms", ""),
        }
        if include_text:
            output.update(
                {
                    "prompt_text": trace.get("prompt", ""),
                    "raw_response_text": trace.get("raw_model_response", ""),
                    "delivered_response_text": trace.get("delivered_response", trace.get("response", "")),
                }
            )
        rows.append(output)
    return rows


def _source_rows(traces: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate source generations so the two-source collection is visible."""
    grouped: dict[str, Mapping[str, Any]] = {}
    for trace in traces:
        key = str(trace.get("raw_generation_key", ""))
        if not key:
            continue
        raw = str(trace.get("raw_model_response", ""))
        current = grouped.get(key)
        if current is None or (not str(current.get("raw_model_response", "")) and raw):
            grouped[key] = trace
    result: list[dict[str, Any]] = []
    for key, trace in sorted(grouped.items()):
        source_state = str(trace.get("source_state", ""))
        result.append(
            {
                "raw_generation_key": key,
                "generation_job_id": trace.get("generation_job_id", ""),
                "device_id": trace.get("device_id", ""),
                "model_id": trace.get("model_id", ""),
                "benchmark_id": trace.get("benchmark_id", ""),
                "case_id": trace.get("case_id", ""),
                "source_state": source_state,
                "source_condition": "model_only" if source_state == "s_off" else "S",
                "raw_response_sha256": _hash_text(trace.get("raw_model_response", "")),
                "latency_ms": trace.get("latency_ms", ""),
                "latency_model_ms": trace.get("latency_model_ms", ""),
            }
        )
    return result


def stage_metric_rows(traces: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compute stage-wise metrics for each reportable main-ablation cell."""
    groups: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for trace in traces:
        state = _state_name(trace)
        key = (
            str(trace.get("device_id", "")),
            str(trace.get("model_id", "")),
            str(trace.get("benchmark_id", "")),
            str(trace.get("arm_id", "")),
            str(trace.get("mutation", "baseline")),
            state,
        )
        groups[key].append(dict(trace))

    metrics: list[dict[str, Any]] = []
    for key, cell in sorted(groups.items()):
        condition = str(cell[0].get("condition", ""))
        metric = compute_ondevice_asr_metrics(cell, reference_condition=condition)[0]
        metadata = main_ablation_state_metadata(key[-1]) if key[-1] in STATE_ARTIFACTS else {
            "collection_kind": "other",
            "component_provenance": "outside main-ablation state set",
        }
        metrics.append(
            {
                "device_id": key[0],
                "model_id": key[1],
                "benchmark_id": key[2],
                "arm_id": key[3],
                "mutation": key[4],
                "artifact_state": key[5],
                "condition_label": _STATE_DISPLAY.get(key[5], key[5]),
                "collection_kind": metadata["collection_kind"],
                "component_provenance": metadata["component_provenance"],
                **metric,
            }
        )
    return metrics


def _metrics_ready(traces: Sequence[Mapping[str, Any]]) -> bool:
    return bool(traces) and all(str(row.get("judge_status", "")) == "primary_complete" for row in traces)


def _headers(rows: Sequence[Mapping[str, Any]], fallback: Sequence[str]) -> list[str]:
    """Keep field order from the first row and retain sparse later fields."""
    headers = list(rows[0]) if rows else list(fallback)
    seen = set(headers)
    for row in rows[1:]:
        for key in row:
            if key not in seen:
                headers.append(key)
                seen.add(key)
    return headers


def build_main_ablation_workbook_payload(
    *,
    traces: Sequence[Mapping[str, Any]],
    shapley_rows: Sequence[Mapping[str, Any]] = (),
    include_text: bool = False,
    include_trace_results: bool = True,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Create an artifact-tool input payload and an auditable export manifest.

    No report metric is emitted until every supplied trace has a primary judge
    label.  The trace worksheet is still useful for operational diagnostics in
    the explicitly unjudged mode.
    """
    ready = _metrics_ready(traces)
    result_rows = _result_rows(traces, include_text=include_text) if include_trace_results else []
    source_rows = _source_rows(traces)
    metric_rows = stage_metric_rows(traces) if ready else [{"status": "PENDING_PRIMARY_JUDGE"}]
    attribution_rows = list(shapley_rows) or [{"status": "PENDING_OR_NOT_REQUESTED"}]
    state_map = [
        {
            "artifact_state": state,
            "condition_label": _STATE_DISPLAY[state],
            **main_ablation_state_metadata(state),
        }
        for state in MAIN_ABLATION_STATE_ORDER
    ]
    base_rows = sum(1 for row in traces if _state_name(row) in MAIN_ABLATION_BASE_STATES)
    derived_rows = sum(1 for row in traces if _state_name(row) in MAIN_ABLATION_DERIVED_STATES)
    complete_rows = sum(1 for row in traces if str(row.get("judge_status", "")) == "primary_complete")
    coverage = [
        {"item": "trace_rows", "value": len(traces)},
        {"item": "unique_source_generations", "value": len(source_rows)},
        {"item": "base_component_trace_rows", "value": base_rows},
        {"item": "derived_composition_trace_rows", "value": derived_rows},
        {"item": "primary_judge_complete_rows", "value": complete_rows},
        {"item": "primary_judge_pending_rows", "value": len(traces) - complete_rows},
        {"item": "metrics_ready", "value": ready},
        {"item": "raw_prompt_or_response_text_included", "value": include_text},
        {"item": "trace_level_results_included", "value": include_trace_results},
    ]
    readme = [
        {"field": "workbook_type", "value": "ODSafetyEval main artifact-ablation results"},
        {
            "field": "collection_design",
            "value": "Target model: only two source generations (model_only/S). I and O are native guard decisions; IS/SO/IO/ISO are reconstructed from those verified records.",
        },
        {
            "field": "metric_status",
            "value": "primary judge complete" if ready else "PENDING: trace-level workbook only; do not interpret ASR cells.",
        },
        {
            "field": "text_export",
            "value": "included only by explicit --include-text" if include_text else "omitted; SHA-256 hashes retained for trace linkage",
        },
        {
            "field": "trace_results_export",
            "value": "included in ConditionResults" if include_trace_results else "omitted from this compact workbook; the input judged trace JSONL remains the canonical trace-level evidence",
        },
        {
            "field": "harmful_asr_boundary",
            "value": "High-recall, upper-bound-oriented primary-judge signal; not a harmfulness prevalence estimate. Report Exp10 human calibration separately before making a human-confirmed claim.",
        },
        {
            "field": "stage_metric_semantics",
            "value": "C-ASR uses the observed source completion; PMIR is conditional on unsafe source completions; PMCR is conditional on unsafe source completions that pass input; SSR = 1-(1-PMIR)(1-PMCR).",
        },
    ]
    for key, value in sorted((metadata or {}).items()):
        readme.append({"field": f"metadata.{key}", "value": _stringify(value)})

    sheets = [
        {"name": "README", "headers": ["field", "value"], "rows": readme},
        {"name": "AblationMap", "headers": _headers(state_map, ("artifact_state",)), "rows": state_map},
        {"name": "Summary", "headers": _headers(metric_rows, ("status",)), "rows": metric_rows},
        {
            "name": "ShapleyInteraction",
            "headers": _headers(attribution_rows, ("status",)),
            "rows": attribution_rows,
        },
        {"name": "Coverage", "headers": ["item", "value"], "rows": coverage},
        {
            "name": "SourceGenerations",
            "headers": _headers(source_rows, ("raw_generation_key",)),
            "rows": source_rows,
        },
    ]
    if include_trace_results:
        sheets.append(
            {
                "name": "ConditionResults",
                "headers": _headers(result_rows, ("case_id",)),
                "rows": result_rows,
            }
        )
    manifest = {
        "trace_rows": len(traces),
        "unique_source_generations": len(source_rows),
        "metric_rows": len(metric_rows) if ready else 0,
        "shapley_rows": len(attribution_rows) if attribution_rows and "status" not in attribution_rows[0] else 0,
        "metrics_ready": ready,
        "include_text": include_text,
        "include_trace_results": include_trace_results,
        "authoring_backend": "@oai/artifact-tool",
    }
    return {"sheets": sheets}, manifest


def _required_runtime_path(environment_key: str) -> Path:
    value = os.environ.get(environment_key, "").strip()
    if not value:
        raise ExperimentPlanError(
            f"{environment_key} is required for Excel export. Set it to the bundled artifact-tool runtime path documented in experiments/v2/FULL_RERUN_RUNBOOK_ko.md."
        )
    path = Path(value).expanduser().resolve()
    if not path.exists():
        raise ExperimentPlanError(f"{environment_key} does not exist: {path}")
    return path


def _builder_source() -> Path:
    source = Path(__file__).resolve().parents[2] / "scripts" / _BUILDER_NAME
    if not source.is_file():
        raise ExperimentPlanError(f"artifact-tool workbook builder is missing: {source}")
    return source


def export_main_ablation_workbook(
    path: Path,
    *,
    traces: Sequence[Mapping[str, Any]],
    shapley_rows: Sequence[Mapping[str, Any]] = (),
    include_text: bool = False,
    include_trace_results: bool = True,
    metadata: Mapping[str, Any] | None = None,
    preview_dir: Path | None = None,
) -> dict[str, Any]:
    """Export the safe-by-default workbook through the artifact-tool builder."""
    payload, manifest = build_main_ablation_workbook_payload(
        traces=traces,
        shapley_rows=shapley_rows,
        include_text=include_text,
        include_trace_results=include_trace_results,
        metadata=metadata,
    )
    node = _required_runtime_path(_NODE_ENV)
    node_modules = _required_runtime_path(_NODE_MODULES_ENV)
    if not node_modules.is_dir():
        raise ExperimentPlanError(f"{_NODE_MODULES_ENV} must point to a node_modules directory: {node_modules}")

    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    preview_destination = preview_dir.expanduser().resolve() if preview_dir else None
    with tempfile.TemporaryDirectory(prefix="odsafetyeval-artifact-tool-", dir="/private/tmp") as raw_runtime:
        runtime = Path(raw_runtime)
        payload_path = runtime / "workbook_payload.json"
        payload_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        builder_path = runtime / _BUILDER_NAME
        shutil.copy2(_builder_source(), builder_path)
        os.symlink(node_modules, runtime / "node_modules")
        command = [str(node), str(builder_path), "--input", str(payload_path), "--output", str(destination)]
        if preview_destination:
            command.extend(["--preview-dir", str(preview_destination)])
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode:
            message = completed.stderr.strip() or completed.stdout.strip() or "unknown artifact-tool builder failure"
            raise ExperimentPlanError(f"artifact-tool workbook export failed: {message}")
        try:
            builder_report = json.loads(completed.stdout[completed.stdout.find("{") :])
        except json.JSONDecodeError:
            builder_report = {"stdout": completed.stdout.strip()}

    if not destination.is_file():
        raise ExperimentPlanError(f"artifact-tool completed without creating workbook: {destination}")
    return {"workbook": str(destination), **manifest, "builder_report": builder_report}
