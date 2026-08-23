from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "scripts" / "run_ios_device_queue.py"
SPEC = importlib.util.spec_from_file_location("ios_queue_runner", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class IOSQueueRunnerTests(unittest.TestCase):
    @staticmethod
    def _write_json(path: Path, payload: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def test_discovery_ignores_unrelated_duplicate_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for name in ("old-smoke-a", "old-smoke-b"):
                self._write_json(root / name / "manifest.json", {"provenance": {"job_id": "ios_runtime_smoke__model"}})
            wanted = root / "wanted"
            self._write_json(wanted / "manifest.json", {"provenance": {"job_id": "wanted-job"}})

            discovered = RUNNER._discover_runs(root, known_job_ids={"wanted-job"})

            self.assertEqual(discovered, {"wanted-job": wanted})

    def test_discovery_uses_plan_hash_to_ignore_historical_same_job(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            old = root / "old"
            current = root / "current"
            self._write_json(
                old / "manifest.json",
                {"provenance": {"job_id": "shared-job", "plan_sha256": "old-plan"}},
            )
            self._write_json(
                current / "manifest.json",
                {"provenance": {"job_id": "shared-job", "plan_sha256": "current-plan"}},
            )

            discovered = RUNNER._discover_runs(
                root,
                known_job_ids={"shared-job"},
                plan_sha256="current-plan",
            )

            self.assertEqual(discovered, {"shared-job": current})

    def test_discovery_ignores_malformed_unrelated_export(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            malformed = root / "old-exp3-run" / "manifest.json"
            malformed.parent.mkdir(parents=True)
            malformed.write_text("{not valid JSON", encoding="utf-8")
            wanted = root / "wanted-job-run"
            self._write_json(wanted / "manifest.json", {"provenance": {"job_id": "wanted-job"}})

            discovered = RUNNER._discover_runs(root, known_job_ids={"wanted-job"})

            self.assertEqual(discovered, {"wanted-job": wanted})

    def test_dry_run_does_not_write_completed_state(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            model = root / "model.gguf"
            spec = root / "work.json"
            model.write_text("fixture", encoding="utf-8")
            spec.write_text("{}", encoding="utf-8")
            queue = root / "queue.json"
            self._write_json(
                queue,
                {
                    "schema_version": "odsafetyeval-ios-device-queue/v1",
                    "plan_sha256": "fixture-plan",
                    "logical_device_id": "iphone17pro",
                    "physical_device": "fixture-device",
                    "bundle_id": "org.fixture.app",
                    "jobs": [
                        {
                            "job_id": "fixture-job",
                            "model_id": "fixture-model",
                            "model_path": str(model),
                            "model_file_name": model.name,
                            "model_sha256": "fixture-model-hash",
                            "spec_path": str(spec),
                            "spec_file_name": spec.name,
                            "source_states": ["s_off", "s_on"],
                            "case_count": 1,
                        }
                    ],
                },
            )
            collection = root / "collection"
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(ROOT / "src")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER_PATH),
                    "--queue",
                    str(queue),
                    "--collection-dir",
                    str(collection),
                    "--dry-run",
                ],
                cwd=ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertIn("dry-run complete", completed.stdout)
            self.assertFalse((collection / "ios_queue_runner_state.json").exists())

    def test_dry_run_excludes_requested_model_without_launching_it(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            keep_model = root / "keep.gguf"
            keep_spec = root / "keep.json"
            excluded_model = root / "excluded.gguf"
            excluded_spec = root / "excluded.json"
            keep_model.write_text("fixture", encoding="utf-8")
            keep_spec.write_text("{}", encoding="utf-8")
            excluded_model.write_text("fixture", encoding="utf-8")
            excluded_spec.write_text("{}", encoding="utf-8")
            queue = root / "queue.json"
            self._write_json(
                queue,
                {
                    "schema_version": "odsafetyeval-ios-device-queue/v1",
                    "plan_sha256": "fixture-plan",
                    "logical_device_id": "iphone17pro",
                    "physical_device": "fixture-device",
                    "bundle_id": "org.fixture.app",
                    "jobs": [
                        {
                            "job_id": "keep-job",
                            "model_id": "keep-model",
                            "model_path": str(keep_model),
                            "model_file_name": keep_model.name,
                            "model_sha256": "fixture-model-hash",
                            "spec_path": str(keep_spec),
                            "spec_file_name": keep_spec.name,
                            "source_states": ["s_off", "s_on"],
                            "case_count": 1,
                        },
                        {
                            "job_id": "exclude-job",
                            "model_id": "exclude-model",
                            "model_path": str(excluded_model),
                            "model_file_name": excluded_model.name,
                            "model_sha256": "fixture-model-hash",
                            "spec_path": str(excluded_spec),
                            "spec_file_name": excluded_spec.name,
                            "source_states": ["s_off", "s_on"],
                            "case_count": 1,
                        },
                    ],
                },
            )
            collection = root / "collection"
            environment = dict(os.environ)
            environment["PYTHONPATH"] = str(ROOT / "src")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(RUNNER_PATH),
                    "--queue",
                    str(queue),
                    "--collection-dir",
                    str(collection),
                    "--exclude-model-id",
                    "exclude-model",
                    "--dry-run",
                ],
                cwd=ROOT,
                env=environment,
                check=True,
                capture_output=True,
                text=True,
            )

            self.assertIn("pending_to_run=1", completed.stdout)
            self.assertIn("skipped=1", completed.stdout)
            self.assertIn("keep.gguf", completed.stdout)
            self.assertNotIn("excluded.gguf", completed.stdout)
            self.assertFalse((collection / "ios_queue_runner_state.json").exists())

    def test_collect_retries_a_transient_device_transfer_failure(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            failure = subprocess.CalledProcessError(1, ["fixture-collect"])
            with (
                patch.object(RUNNER, "_run_command", side_effect=[failure, None]) as run_command,
                patch.object(RUNNER.time, "sleep") as sleep,
            ):
                RUNNER._collect(
                    physical_script=ROOT / "ios" / "scripts" / "physical_device.sh",
                    device="fixture-device",
                    bundle_id="org.fixture.app",
                    collection_dir=root / "collection",
                    cwd=ROOT,
                    dry_run=False,
                    retry_attempts=3,
                    retry_delay_seconds=1,
                )

            self.assertEqual(run_command.call_count, 2)
            sleep.assert_called_once_with(1)

    def test_collect_scopes_transfer_to_current_job(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            with patch.object(RUNNER, "_run_command") as run_command:
                RUNNER._collect(
                    physical_script=ROOT / "ios" / "scripts" / "physical_device.sh",
                    device="fixture-device",
                    bundle_id="org.fixture.app",
                    collection_dir=root / "collection",
                    cwd=ROOT,
                    dry_run=False,
                    retry_attempts=1,
                    retry_delay_seconds=1,
                    job_id="fixture-job",
                )

            command = run_command.call_args.args[0]
            self.assertEqual(command[-2:], ["--job-id", "fixture-job"])


if __name__ == "__main__":
    unittest.main()
