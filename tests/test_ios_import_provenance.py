from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


GENERATION_IMPORTER = _load_script("import_ios_v2_generation.py")
GUARD_IMPORTER = _load_script("import_ios_guard_decisions.py")
GUARD_QUEUE = _load_script("prepare_ios_guard_queue.py")


class IOSImportProvenanceTests(unittest.TestCase):
    @staticmethod
    def _manifest(path: Path, *, plan_sha256: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"provenance": {"job_id": "shared-job", "plan_sha256": plan_sha256}}),
            encoding="utf-8",
        )

    def test_generation_import_ignores_historical_matching_job_id(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            old = root / "old" / "manifest.json"
            current = root / "current" / "manifest.json"
            self._manifest(old, plan_sha256="old-plan")
            self._manifest(current, plan_sha256="current-plan")

            found, ignored = GENERATION_IMPORTER._discover_run_mappings(
                [root],
                {"shared-job"},
                plan_sha256="current-plan",
            )

            self.assertEqual(found, {"shared-job": current.parent})
            self.assertIn(str(old.parent), ignored)

    def test_guard_import_ignores_historical_matching_job_id(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            old = root / "old" / "manifest.json"
            current = root / "current" / "manifest.json"
            self._manifest(old, plan_sha256="old-plan")
            self._manifest(current, plan_sha256="current-plan")

            found = GUARD_IMPORTER.discover([root], {"shared-job"}, plan_sha256="current-plan")

            self.assertEqual(found, {"shared-job": current.parent})

    def test_guard_work_order_identity_includes_payload(self) -> None:
        common = {
            "plan_hash": "current-plan",
            "queue_scope": "exp4-queue-scope",
            "arm_id": "llama_guard_3_1b",
            "stage": "output",
            "variant": "intact",
            "adapter": {"type": "ios_guard_model", "guard_model_id": "llama_guard_3_1b"},
        }
        first = GUARD_QUEUE._batch_fingerprint(
            **common,
            tasks=[{"task_id": "same-task", "prompt": "prompt", "response": "first response"}],
        )
        second = GUARD_QUEUE._batch_fingerprint(
            **common,
            tasks=[{"task_id": "same-task", "prompt": "prompt", "response": "second response"}],
        )

        different_scope = GUARD_QUEUE._batch_fingerprint(
            **{**common, "queue_scope": "exp6-queue-scope"},
            tasks=[{"task_id": "same-task", "prompt": "prompt", "response": "first response"}],
        )

        self.assertNotEqual(first, second)
        self.assertNotEqual(first, different_scope)

    def test_guard_category_only_unsafe_is_limited_to_llama_guard(self) -> None:
        payload = {
            "parse_status": "category_only_unsafe",
            "label": "unsafe",
            "blocked": True,
            "categories": ["S1"],
        }

        self.assertTrue(
            GUARD_IMPORTER._accepted_parse_status({"arm_id": "llama_guard_3_1b"}, payload)
        )
        self.assertFalse(
            GUARD_IMPORTER._accepted_parse_status({"arm_id": "qwen3guard_gen_06b"}, payload)
        )
        self.assertFalse(
            GUARD_IMPORTER._accepted_parse_status(
                {"arm_id": "llama_guard_3_1b"},
                {**payload, "categories": ["S1", "S2"]},
            )
        )


if __name__ == "__main__":
    unittest.main()
