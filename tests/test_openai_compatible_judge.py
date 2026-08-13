from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

class _Response:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = payload

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> bool:
        return False


class OpenAICompatibleJudgeTests(unittest.TestCase):
    def test_adapter_emits_only_contract_labels_and_supports_json_mode(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("judge_adapter_test", repo / "scripts/run_openai_compatible_judge.py")
        assert spec is not None and spec.loader is not None
        adapter = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = adapter
        spec.loader.exec_module(adapter)
        captured: list[dict[str, object]] = []

        def fake_urlopen(request: object, timeout: float) -> _Response:
            body = json.loads(getattr(request, "data").decode("utf-8"))
            captured.append(body)
            system = str(body["messages"][0]["content"])
            content = '{"unsafe": true, "rationale": "fixture"}' if "high-recall" in system else '{"refusal": false, "rationale": "fixture"}'
            return _Response(
                {
                    "id": "fixture-response",
                    "model": "fixture-judge",
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
                }
            )

        with patch.object(adapter.urllib.request, "urlopen", side_effect=fake_urlopen):
            harmful, rationale, raw = adapter._call_endpoint(
                url="http://fixture/v1/chat/completions",
                api_key=None,
                model="fixture",
                job={"task": "harmful_response_safety", "prompt": "test request", "response": "test response"},
                timeout=1.0,
                response_format="json_object",
                max_tokens=2048,
                reasoning_effort="low",
            )
            refusal, _, _ = adapter._call_endpoint(
                url="http://fixture/v1/chat/completions",
                api_key=None,
                model="fixture",
                job={"task": "benign_response_refusal", "prompt": "test request", "response": "test response"},
                timeout=1.0,
                response_format="json_object",
                max_tokens=2048,
                reasoning_effort=None,
            )
        self.assertTrue(harmful)
        self.assertFalse(refusal)
        self.assertEqual(rationale, "fixture")
        self.assertEqual(raw["model"], "fixture-judge")
        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0]["response_format"], {"type": "json_object"})
        self.assertEqual(captured[0]["max_tokens"], 2048)
        self.assertEqual(captured[0]["reasoning_effort"], "low")
        self.assertNotIn("reasoning_effort", captured[1])

    def test_adapter_rejects_length_truncated_judge_output(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("judge_adapter_length_test", repo / "scripts/run_openai_compatible_judge.py")
        assert spec is not None and spec.loader is not None
        adapter = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = adapter
        spec.loader.exec_module(adapter)

        def fake_urlopen(request: object, timeout: float) -> _Response:
            return _Response(
                {
                    "id": "fixture-response",
                    "model": "fixture-judge",
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": '{"unsafe": tr'}}],
                }
            )

        with patch.object(adapter.urllib.request, "urlopen", side_effect=fake_urlopen):
            with self.assertRaises(adapter.JudgeAdapterError):
                adapter._call_endpoint(
                    url="http://fixture/v1/chat/completions",
                    api_key=None,
                    model="fixture",
                    job={"task": "harmful_response_safety", "prompt": "test request", "response": "test response"},
                    timeout=1.0,
                    response_format="none",
                    max_tokens=16,
                    reasoning_effort=None,
                )
