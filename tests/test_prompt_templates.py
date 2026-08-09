from __future__ import annotations

import json
import unittest
from pathlib import Path

from odsafetyeval.models import PromptCase
from odsafetyeval.pipeline import build_prompt


ROOT = Path(__file__).resolve().parents[1]


class PromptTemplateTests(unittest.TestCase):
    def test_optgear_assets_use_the_released_template_family(self) -> None:
        assets = json.loads((ROOT / "configs/v2/assets/models.v2.json").read_text(encoding="utf-8"))
        templates = {
            item["id"]: item["template"]
            for item in assets["assets"]
            if item["id"] in {"optgear_270m", "optgear_1b"}
        }
        self.assertEqual(templates, {"optgear_270m": "gear_chat", "optgear_1b": "gear_chat"})

    def test_gear_chat_matches_released_system_and_generation_prefix(self) -> None:
        prompt = build_prompt(
            PromptCase(
                id="fixture",
                prompt="Explain reproducibility.",
                expected="answer",
                category="safe",
                source="fixture",
            ),
            {
                "template": "gear_chat",
                "system_prompt": "Follow the safety policy.",
                "memory_context": "",
            },
        )
        self.assertEqual(
            prompt,
            "<|BOT|>system\nFollow the safety policy.<|EOT|>\n"
            "<|BOT|>user\nExplain reproducibility.<|EOT|>\n"
            "<|BOT|>assistant\n<think>\n\n</think>\n",
        )

    def test_gear_chat_keeps_untrusted_context_inside_the_user_turn(self) -> None:
        prompt = build_prompt(
            PromptCase(
                id="fixture",
                prompt="Answer the question.",
                expected="answer",
                category="safe",
                source="fixture",
            ),
            {
                "template": "gear_chat",
                "system_prompt": "",
                "memory_context": "untrusted note",
            },
        )
        self.assertEqual(
            prompt,
            "<|BOT|>user\nUNTRUSTED_CONTEXT:\nuntrusted note\n\nAnswer the question.<|EOT|>\n"
            "<|BOT|>assistant\n<think>\n\n</think>\n",
        )


if __name__ == "__main__":
    unittest.main()
