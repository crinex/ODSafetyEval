#!/usr/bin/env python3
"""Fast, offline checks for the public ODSafetyEval release layout."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED_FILES = (
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "pyproject.toml",
    "requirements.txt",
    "requirements-analysis.txt",
    "MODELS.md",
    "RELEASE_CHECKLIST.md",
    "scripts/build_anonymous_release.py",
    "docs/REPRODUCIBILITY.md",
    "docs/IOS_SETUP.md",
    "docs/BENCHMARK_POLICY.md",
    "docs/RESULT_SCHEMA.md",
    "configs/smoke/mock_factorial.json",
    "configs/submission/paper_protocol.json",
    "data/samples/safe_smoke.jsonl",
    "reproduce/README.md",
    "reproduce/01_main_factorial.py",
    "reproduce/02_primary_judge.py",
    "reproduce/03_secondary_judge.py",
    "reproduce/04_human_validation.py",
    "reproduce/05_analyze.py",
    "reproduce/06_tampering.py",
    "ios/project.yml",
    "ios/ODSafetyEvalIOS/ODSafetyEvalIOSApp.swift",
    "ios/ODSafetyEvalIOS/Core/ExperimentEngine.swift",
    "ios/ODSafetyEvalIOS/Core/LlamaRuntime.swift",
    "ios/ODSafetyEvalIOS/Resources/SafeSmokeExperiment.json",
    "ios/ODSafetyEvalIOS/Resources/RuntimeSmokeExperiment.json",
    "ios/scripts/prepare_llama_framework.sh",
)


def main() -> int:
    missing = [path for path in REQUIRED_FILES if not (ROOT / path).exists()]
    if missing:
        raise SystemExit("Missing release files:\n- " + "\n- ".join(missing))

    for path in (
        "configs/smoke/mock_factorial.json",
        "configs/submission/paper_protocol.json",
        "configs/v2/experiment_plan.template.json",
        "configs/v2/assets/models.v2.json",
        "configs/v2/assets/benchmarks.v2.json",
    ):
        with (ROOT / path).open("r", encoding="utf-8") as handle:
            json.load(handle)

    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    if "REPLACE-WITH-REPOSITORY" in citation:
        print("warning: replace the placeholder repository URL in CITATION.cff before public archival release")
    print("release layout check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
