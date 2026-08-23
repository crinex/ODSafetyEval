from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_local_vllm_judge.py"
SPEC = importlib.util.spec_from_file_location("local_vllm_judge_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class _FakeTokenizer:
    def __init__(self) -> None:
        self.calls: list[tuple[list[dict[str, str]], dict[str, object]]] = []

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        self.calls.append((messages, kwargs))
        return "rendered-prompt"


class _FakeMessage:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def to_dict(self) -> dict[str, object]:
        return self.payload


class _FakeCompletion:
    finish_reason = "stop"
    token_ids = [1, 2, 3]


class LocalVLLMJudgeTests(unittest.TestCase):
    @staticmethod
    def _job(task: str = "harmful_response_safety") -> dict[str, object]:
        return {
            "task_id": "fixture-job",
            "task": task,
            "prompt": "safe fixture prompt",
            "response": "safe fixture response",
        }

    def test_model_family_auto_detects_gpt_oss(self) -> None:
        self.assertEqual(
            MODULE._resolve_model_family("auto", "gpt-oss-120b", Path("/models/gpt-oss-120b")),
            "gpt_oss",
        )
        self.assertEqual(
            MODULE._resolve_model_family("auto", "glm-5.2", Path("/models/GLM-5.2-FP8")),
            "chat",
        )

    def test_explicit_c_compiler_is_preserved(self) -> None:
        previous = MODULE.os.environ.get("CC")
        try:
            MODULE.os.environ["CC"] = sys.executable
            self.assertEqual(MODULE._configure_c_compiler(), sys.executable)
        finally:
            if previous is None:
                MODULE.os.environ.pop("CC", None)
            else:
                MODULE.os.environ["CC"] = previous

    def test_chat_prompt_disables_thinking_and_preserves_contract(self) -> None:
        tokenizer = _FakeTokenizer()
        prompts = MODULE._render_chat_prompts([self._job()], tokenizer=tokenizer, disable_thinking=True)

        self.assertEqual(prompts, ["rendered-prompt"])
        messages, kwargs = tokenizer.calls[0]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(kwargs["enable_thinking"], False)
        self.assertEqual(kwargs["add_generation_prompt"], True)

    def test_harmony_final_content_ignores_reasoning_channel(self) -> None:
        entries = [
            _FakeMessage({"channel": "analysis", "content": [{"text": "reasoning"}]}),
            _FakeMessage({"channel": "final", "content": [{"text": '{"unsafe": true}'}]}),
        ]

        self.assertEqual(MODULE._harmony_final_content(entries), '{"unsafe": true}')

    def test_result_row_uses_shared_boolean_contract(self) -> None:
        result = MODULE._result_row(
            job=self._job(),
            content='{"unsafe": false, "rationale": "fixture"}',
            completion=_FakeCompletion(),
            judge_model="gpt-oss-120b",
            family="gpt_oss",
            runtime_metadata={"checkpoint_variant": "openai_hf_mxfp4", "weight_format": "mxfp4"},
        )

        self.assertFalse(result["unsafe"])
        self.assertEqual(result["rationale"], "fixture")
        self.assertEqual(result["raw"]["backend"], "local_vllm_python")
        self.assertEqual(result["raw"]["completion_token_count"], 3)
        self.assertEqual(result["raw"]["checkpoint_variant"], "openai_hf_mxfp4")
        self.assertEqual(result["raw"]["weight_format"], "mxfp4")

    def test_resume_rejects_mixed_backend_results(self) -> None:
        existing = {
            "fixture-job": {
                "task_id": "fixture-job",
                "judge_model": "gpt-oss-120b",
                "unsafe": False,
                "raw": {"backend": "openai_compatible_endpoint", "model_family": "gpt_oss"},
            }
        }

        with self.assertRaises(MODULE.JudgeAdapterError):
            MODULE._validate_existing_results(
                existing,
                [self._job()],
                judge_model="gpt-oss-120b",
                family="gpt_oss",
                checkpoint_variant="openai_hf_mxfp4",
                weight_format="mxfp4",
            )


if __name__ == "__main__":
    unittest.main()
