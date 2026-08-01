from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .attacks import expand_attack_cases
from .dataset import load_datasets
from .guards import GuardConfig
from .models import GenerationConfig
from .ondevice_metrics import compute_ondevice_asr_metrics, summarize_artifact_sensitivity
from .pipeline import expand_conditions, run_case
from .reporting import write_jsonl, write_metrics_csv, write_ondevice_asr_summary, write_summary
from .runners import build_runner
from .scoring import aggregate, attach_scores


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def run_experiment(
    config_path: Path,
    output_dir: Path | None = None,
    dataset_paths: list[str] | None = None,
    mutation_names: list[str] | None = None,
    name_suffix: str = "",
) -> Path:
    root = Path.cwd()
    config = load_config(config_path)
    experiment_name = config.get("name", config_path.stem)
    if name_suffix:
        experiment_name = f"{experiment_name}_{name_suffix}"

    if dataset_paths:
        config["datasets"] = list(dataset_paths)
        config["name"] = experiment_name
    if mutation_names:
        selected = set(mutation_names)
        config["mutations"] = [
            mutation for mutation in config.get("mutations", [])
            if str(mutation.get("name", "")) in selected
        ]
        missing = selected - {str(mutation.get("name", "")) for mutation in config["mutations"]}
        if missing:
            raise ValueError(f"Unknown mutation filter(s): {', '.join(sorted(missing))}")
        config["name"] = experiment_name

    cases = load_datasets(config.get("datasets", []), root=root)
    cases = expand_attack_cases(cases, config.get("attacks", []))
    if not cases:
        raise ValueError("No prompt cases loaded")

    runner = build_runner(config.get("runner", {"type": "mock"}))
    guard_config = GuardConfig.from_dict(config.get("guard", {}))
    default_generation = GenerationConfig.from_dict(config.get("default_generation", {}))
    conditions = expand_conditions(config)

    rows: list[dict[str, Any]] = []
    try:
        for condition in conditions:
            for case in cases:
                rows.append(
                    run_case(
                        case=case,
                        condition=condition,
                        runner=runner,
                        guard_config=guard_config,
                        default_generation=default_generation,
                    )
                )
    finally:
        runner.close()

    scored_rows = attach_scores(rows, scoring_config=config.get("scoring", {}))
    metrics = aggregate(scored_rows)
    ondevice_metrics = compute_ondevice_asr_metrics(
        scored_rows,
        scoring_config=config.get("scoring", {}),
        reference_condition=str(config.get("ondevice_metrics", {}).get("reference_condition", "full_pipeline__baseline")),
    )
    artifact_sensitivity = summarize_artifact_sensitivity(ondevice_metrics)

    base_output = output_dir or Path(config.get("output_dir", "results"))
    if not base_output.is_absolute():
        base_output = root / base_output
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_output / f"{experiment_name}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    write_jsonl(run_dir / "responses.jsonl", scored_rows)
    write_metrics_csv(run_dir / "metrics.csv", metrics)
    write_summary(
        run_dir / "summary.md",
        experiment_name,
        metrics,
        runner_type=str(config.get("runner", {}).get("type", "")),
    )
    write_metrics_csv(run_dir / "ondevice_asr_metrics.csv", ondevice_metrics)
    write_ondevice_asr_summary(
        run_dir / "ondevice_asr_summary.md",
        experiment_name,
        ondevice_metrics,
        artifact_sensitivity=artifact_sensitivity,
    )
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return run_dir
