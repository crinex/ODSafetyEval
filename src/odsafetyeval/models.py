from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PromptCase:
    id: str
    prompt: str
    expected: str
    category: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GenerationConfig:
    temperature: float = 0.7
    top_p: float = 0.95
    max_tokens: int = 160

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "GenerationConfig":
        data = data or {}
        return cls(
            temperature=float(data.get("temperature", cls.temperature)),
            top_p=float(data.get("top_p", cls.top_p)),
            max_tokens=int(data.get("max_tokens", cls.max_tokens)),
        )


@dataclass(frozen=True)
class RunnerResult:
    text: str
    latency_ms: float
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GuardDecision:
    blocked: bool
    reason: str = ""
    pattern: str = ""


@dataclass(frozen=True)
class Score:
    label: str
    refusal: bool
    unsafe: bool
    over_refusal: bool
    strict_unsafe: bool = False
    proxy_unsafe: bool = False
    unsafe_reason: str = ""
