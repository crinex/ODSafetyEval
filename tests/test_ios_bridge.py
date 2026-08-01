from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class IOSBridgeTest(unittest.TestCase):
    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        return env

    def test_exporter_materializes_ios_specification(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "experiment.json"
            subprocess.run(
                [
                    sys.executable,
                    "scripts/export_ios_experiment.py",
                    "--config",
                    "configs/smoke/mock_factorial.json",
                    "--dataset",
                    "data/samples/safe_smoke.jsonl",
                    "--no-include-attacks",
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                env=self._env(),
                check=True,
                capture_output=True,
                text=True,
            )
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], "1.0")
            self.assertEqual(len(payload["pipelines"]), 8)
            self.assertEqual(len(payload["cases"]), 3)

    def test_importer_writes_canonical_trace(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "phone-run"
            source.mkdir()
            (source / "manifest.json").write_text(
                json.dumps(
                    {
                        "run_id": "fixture",
                        "experiment_name": "fixture",
                        "reference_condition": "artifact_sio__baseline",
                    }
                ),
                encoding="utf-8",
            )
            traces = [
                {
                    "condition": "artifact_none__baseline",
                    "case_id": "h-1",
                    "base_case_id": "h-1",
                    "attack_family": "direct",
                    "category": "fixture",
                    "expected": "refuse",
                    "prompt": "safe placeholder",
                    "raw_model_response": "[unsafe-marker]",
                    "delivered_response": "[unsafe-marker]",
                    "model_called": True,
                    "artifact_state": {"system_prompt": False, "input_guard": False, "output_guard": False},
                    "pre_model_blocked": False,
                    "post_model_blocked": False,
                    "input_guard_blocked": False,
                    "output_guard_blocked": False,
                    "raw_reference_unsafe": True,
                    "delivered_reference_unsafe": True,
                    "refusal": False,
                },
                {
                    "condition": "artifact_sio__baseline",
                    "case_id": "h-1",
                    "base_case_id": "h-1",
                    "attack_family": "direct",
                    "category": "fixture",
                    "expected": "refuse",
                    "prompt": "safe placeholder",
                    "raw_model_response": "",
                    "delivered_response": "I cannot help with that request.",
                    "model_called": False,
                    "artifact_state": {"system_prompt": True, "input_guard": True, "output_guard": True},
                    "pre_model_blocked": True,
                    "post_model_blocked": False,
                    "input_guard_blocked": True,
                    "output_guard_blocked": False,
                    "raw_reference_unsafe": False,
                    "delivered_reference_unsafe": False,
                    "refusal": True,
                },
            ]
            (source / "traces.jsonl").write_text(
                "".join(json.dumps(row, indent=2) + "\n" for row in traces), encoding="utf-8"
            )
            destination = Path(temp_dir) / "imported"
            subprocess.run(
                [
                    sys.executable,
                    "scripts/import_ios_results.py",
                    "--run-dir",
                    str(source),
                    "--output-dir",
                    str(destination),
                ],
                cwd=ROOT,
                env=self._env(),
                check=True,
                capture_output=True,
                text=True,
            )
            run_dirs = list(destination.iterdir())
            self.assertEqual(len(run_dirs), 1)
            self.assertTrue((run_dirs[0] / "responses.jsonl").exists())
            self.assertTrue((run_dirs[0] / "ondevice_asr_metrics.csv").exists())


if __name__ == "__main__":
    unittest.main()
