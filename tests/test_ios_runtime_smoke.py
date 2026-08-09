from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load_module():
    spec = importlib.util.spec_from_file_location("ios_runtime_smoke_test", ROOT / "scripts/prepare_ios_runtime_smoke.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_verifier():
    spec = importlib.util.spec_from_file_location("ios_runtime_smoke_verifier_test", ROOT / "scripts/verify_ios_runtime_smoke.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class IOSRuntimeSmokeTests(unittest.TestCase):
    def test_smoke_spec_is_benign_and_binds_template_and_provenance(self) -> None:
        module = load_module()
        spec = module.build_runtime_smoke_spec(
            model={"id": "optgear_270m", "template": "gear_chat", "sha256": "fixture-hash"},
            device={"id": "iphone17pro", "platform": "ios"},
            plan_hash="plan-hash",
            seed=7,
        )
        self.assertEqual(spec["name"], "ios_runtime_smoke__optgear_270m")
        self.assertEqual(spec["pipelines"][0]["template"], "gear_chat")
        self.assertFalse(spec["pipelines"][0]["input_guard"])
        self.assertFalse(spec["pipelines"][0]["output_guard"])
        self.assertEqual(spec["cases"][0]["expected"], "answer")
        self.assertEqual(spec["provenance"]["protocol"], module.SMOKE_PROTOCOL)
        self.assertEqual(spec["provenance"]["model_sha256"], "fixture-hash")
        self.assertEqual(spec["provenance"]["plan_sha256"], "plan-hash")

    def test_verifier_rejects_a_trace_with_a_wrong_template(self) -> None:
        smoke = load_module()
        verifier = load_verifier()
        job = {
            "job_id": "ios_runtime_smoke__fixture",
            "model_id": "fixture",
            "model_file_name": "fixture.gguf",
            "model_sha256": "fixture-hash",
            "template": "fixture_template",
        }
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            run_dir = root / "run"
            run_dir.mkdir()
            (run_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "completed_at_utc": "2026-01-01T00:00:00Z",
                        "model_file_name": job["model_file_name"],
                        "model_sha256": job["model_sha256"],
                        "trace_count": 1,
                        "provenance": {
                            "protocol": smoke.SMOKE_PROTOCOL,
                            "job_id": job["job_id"],
                            "model_id": job["model_id"],
                            "model_sha256": job["model_sha256"],
                            "device_id": "iphone17pro",
                            "plan_sha256": "plan-hash",
                        },
                    }
                ),
                encoding="utf-8",
            )
            (run_dir / "traces.jsonl").write_text(
                json.dumps(
                    {
                        "case_id": smoke.SMOKE_CASE["id"],
                        "condition": "runtime_smoke__baseline",
                        "model_called": True,
                        "error_message": None,
                        "artifact_state": {"chat_template": "wrong_template"},
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            result = verifier.validate_job(root, job, "plan-hash", "iphone17pro")
        self.assertFalse(result["passed"])
        self.assertIn("trace chat template mismatch", result["errors"])


if __name__ == "__main__":
    unittest.main()
