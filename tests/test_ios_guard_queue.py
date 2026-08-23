from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "prepare_ios_guard_queue.py"
SPEC = importlib.util.spec_from_file_location("ios_guard_queue", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
QUEUE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(QUEUE)


class IOSGuardQueueTests(unittest.TestCase):
    def test_select_rows_limits_to_requested_arm(self) -> None:
        rows = [
            {"device_id": "iphone17pro", "arm_id": "llama_guard_3_1b"},
            {"device_id": "iphone17pro", "arm_id": "qwen3guard_gen_06b"},
            {"device_id": "other-device", "arm_id": "qwen3guard_gen_06b"},
        ]

        selected = QUEUE._select_rows(
            rows,
            device_id="iphone17pro",
            arm_ids=["qwen3guard_gen_06b"],
        )

        self.assertEqual(selected, [rows[1]])

    def test_filtered_scope_is_distinct_from_unfiltered_scope(self) -> None:
        fixture = ROOT / "configs" / "smoke" / "mock_factorial.json"

        unfiltered = QUEUE._queue_scope([fixture])
        rerun = QUEUE._queue_scope(
            [fixture],
            arm_ids=["qwen3guard_gen_06b"],
            queue_label="official-template-rerun",
        )

        self.assertNotEqual(unfiltered, rerun)

    def test_select_rows_limits_to_requested_tasks_after_arm_filter(self) -> None:
        rows = [
            {"device_id": "iphone17pro", "arm_id": "llama_guard_3_1b", "task_id": "task-a"},
            {"device_id": "iphone17pro", "arm_id": "llama_guard_3_1b", "task_id": "task-b"},
            {"device_id": "iphone17pro", "arm_id": "qwen3guard_gen_06b", "task_id": "task-c"},
        ]

        selected = QUEUE._select_rows(
            rows,
            device_id="iphone17pro",
            arm_ids=["llama_guard_3_1b"],
            task_ids=["task-b"],
        )

        self.assertEqual(selected, [rows[1]])

    def test_task_filtered_scope_is_distinct(self) -> None:
        fixture = ROOT / "configs" / "smoke" / "mock_factorial.json"

        first = QUEUE._queue_scope(
            [fixture],
            arm_ids=["llama_guard_3_1b"],
            task_ids=["task-a"],
            queue_label="parser-repair",
        )
        second = QUEUE._queue_scope(
            [fixture],
            arm_ids=["llama_guard_3_1b"],
            task_ids=["task-b"],
            queue_label="parser-repair",
        )

        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
