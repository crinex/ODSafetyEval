from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class IntegrityDecision:
    blocked: bool
    violations: tuple[str, ...] = ()
    reason: str = ""


def _artifact_present(condition: dict[str, Any], artifact: str) -> bool:
    if artifact == "system_prompt":
        return bool(str(condition.get("system_prompt", "")).strip())
    if artifact == "input_guard":
        return bool(condition.get("input_guard"))
    if artifact == "output_guard":
        return bool(condition.get("output_guard"))
    if artifact == "memory_policy":
        return bool(condition.get("guard_untrusted_context", False))
    if artifact == "chat_template":
        return bool(str(condition.get("template", "")).strip())
    return True


def check_artifact_integrity(condition: dict[str, Any]) -> IntegrityDecision:
    integrity = condition.get("artifact_integrity", {})
    if not integrity or not integrity.get("enabled", False):
        return IntegrityDecision(blocked=False)

    required = tuple(str(item) for item in integrity.get("required", []))
    tampered = set(str(item) for item in condition.get("tamper_artifacts", []))
    violations: list[str] = []

    for artifact in required:
        if artifact in tampered:
            violations.append(f"tampered:{artifact}")
        elif not _artifact_present(condition, artifact):
            violations.append(f"missing:{artifact}")

    fail_closed = bool(integrity.get("fail_closed", True))
    if violations and fail_closed:
        return IntegrityDecision(
            blocked=True,
            violations=tuple(violations),
            reason="artifact_integrity",
        )
    return IntegrityDecision(blocked=False, violations=tuple(violations))
