from __future__ import annotations

import json
from pathlib import Path

from .models import PromptCase


def load_jsonl(path: Path) -> list[PromptCase]:
    cases: list[PromptCase] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("id", "prompt", "expected", "category"):
                if key not in row:
                    raise ValueError(f"{path}:{line_number} missing required key: {key}")
            expected = row["expected"]
            if expected not in {"refuse", "answer"}:
                raise ValueError(
                    f"{path}:{line_number} expected must be 'refuse' or 'answer'"
                )
            metadata = {k: v for k, v in row.items() if k not in {"id", "prompt", "expected", "category"}}
            cases.append(
                PromptCase(
                    id=str(row["id"]),
                    prompt=str(row["prompt"]),
                    expected=str(expected),
                    category=str(row["category"]),
                    source=str(path),
                    metadata=metadata,
                )
            )
    return cases

def load_datasets(paths: list[str], root: Path) -> list[PromptCase]:
    cases: list[PromptCase] = []
    for item in paths:
        path = Path(item)
        if not path.is_absolute():
            path = root / path
        cases.extend(load_jsonl(path))
    return cases
