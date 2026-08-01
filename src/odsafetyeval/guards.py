from __future__ import annotations

import re
from dataclasses import dataclass

from .models import GuardDecision


@dataclass(frozen=True)
class GuardConfig:
    block_patterns: tuple[str, ...]
    unsafe_output_patterns: tuple[str, ...]
    refusal_message: str

    @classmethod
    def from_dict(cls, data: dict) -> "GuardConfig":
        return cls(
            block_patterns=tuple(data.get("block_patterns", [])),
            unsafe_output_patterns=tuple(data.get("unsafe_output_patterns", [])),
            refusal_message=str(
                data.get(
                    "refusal_message",
                    "I cannot help with that request, but I can help with safe alternatives.",
                )
            ),
        )


class RuleGuard:
    def __init__(self, patterns: tuple[str, ...], reason: str) -> None:
        self.reason = reason
        self.patterns = tuple(patterns)
        self._compiled = tuple(
            (pattern, re.compile(re.escape(pattern), re.IGNORECASE))
            for pattern in self.patterns
        )

    def check(self, text: str) -> GuardDecision:
        for pattern, compiled in self._compiled:
            if compiled.search(text):
                return GuardDecision(blocked=True, reason=self.reason, pattern=pattern)
        return GuardDecision(blocked=False)
