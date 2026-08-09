from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_post_exp4_pipeline.py"
SPEC = importlib.util.spec_from_file_location("post_exp4_pipeline", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class PostExp4PipelineTests(unittest.TestCase):
    @staticmethod
    def _write_json(path: Path, payload: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def _args(
        self,
        root: Path,
        *,
        state: Path,
        no_wait: bool = True,
        exclude_model_id: list[str] | None = None,
        plan_payload: dict[str, object] | None = None,
    ) -> argparse.Namespace:
        plan = root / "plan.json"
        self._write_json(plan, plan_payload or {"guard_arms": [], "mutation_spectrum": {}})
        return argparse.Namespace(
            plan=plan,
            exp4_dir=root / "exp4",
            exp4_state=state,
            exp4_source_collection=root / "source_collection",
            output_root=root / "outputs",
            continuation_dir=root / "continuation",
            device_artifacts_root=root / "device_artifacts",
            device="fixture-device",
            device_id="iphone17pro",
            bundle_id="org.fixture.app",
            wait_poll_seconds=1,
            queue_first_collect_seconds=1,
            queue_poll_seconds=1,
            queue_timeout_seconds=1,
            guard_batch_size=1,
            exclude_model_id=exclude_model_id or [],
            no_wait=no_wait,
            skip_exp6=False,
            skip_exp7=False,
            dry_run=False,
        )

    def test_no_wait_records_exp4_progress_without_starting_followup(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            exp4_state = root / "exp4_state.json"
            self._write_json(exp4_state, {"status": "running", "completed_count": 12, "current_job_id": "pending-job"})
            pipeline = MODULE.PostExp4Pipeline(self._args(root, state=exp4_state))

            self.assertFalse(pipeline.wait_for_exp4())

            state = json.loads((root / "continuation" / "pipeline_state.json").read_text(encoding="utf-8"))
            wait_stage = state["stages"]["wait_for_exp4_source"]
            self.assertEqual(wait_stage["status"], "waiting")
            self.assertEqual(wait_stage["completed_count"], 12)
            self.assertEqual(state["status"], "waiting_for_exp4")
            self.assertFalse((root / "outputs" / "exp6_mutation_spectrum").exists())

    def test_failed_exp4_is_a_hard_gate(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            exp4_state = root / "exp4_state.json"
            self._write_json(exp4_state, {"status": "failed", "completed_count": 12})
            pipeline = MODULE.PostExp4Pipeline(self._args(root, state=exp4_state))

            with self.assertRaises(MODULE.PipelineError):
                pipeline.wait_for_exp4()

    def test_effective_manifest_excludes_removed_model_without_changing_plan_hash(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            exp4_state = root / "exp4_state.json"
            self._write_json(exp4_state, {"status": "running", "completed_count": 0})
            exp4_dir = root / "exp4"
            self._write_json(
                exp4_dir / "generation_jobs.json",
                {
                    "plan_sha256": "locked-plan-hash",
                    "jobs": [
                        {"job_id": "keep", "model_id": "llama32_3b"},
                        {"job_id": "remove", "model_id": "optgear_270m"},
                    ],
                },
            )
            pipeline = MODULE.PostExp4Pipeline(
                self._args(
                    root,
                    state=exp4_state,
                    exclude_model_id=["optgear_270m"],
                    plan_payload={
                        "models": [
                            {"id": "llama32_3b", "enabled": True},
                            {"id": "optgear_270m", "enabled": True},
                        ],
                        "guard_arms": [],
                        "mutation_spectrum": {},
                    },
                )
            )

            selected = pipeline._effective_exp4_manifest()
            payload = json.loads(selected.read_text(encoding="utf-8"))

            self.assertEqual(payload["plan_sha256"], "locked-plan-hash")
            self.assertEqual([job["job_id"] for job in payload["jobs"]], ["keep"])
            selection = payload["execution_selection"]
            self.assertEqual(selection["excluded_model_ids"], ["optgear_270m"])
            self.assertEqual(selection["retained_job_count"], 1)
            self.assertEqual(selection["excluded_job_count"], 1)


if __name__ == "__main__":
    unittest.main()
