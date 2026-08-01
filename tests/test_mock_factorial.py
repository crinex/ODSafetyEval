from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from odsafetyeval.experiment import run_experiment


ROOT = Path(__file__).resolve().parents[1]


class MockFactorialTest(unittest.TestCase):
    def test_safe_smoke_covers_full_factorial_and_stage_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = run_experiment(
                ROOT / "configs/smoke/mock_factorial.json",
                output_dir=Path(temp_dir),
            )
            response_rows = [
                json.loads(line)
                for line in (run_dir / "responses.jsonl").read_text(encoding="utf-8").splitlines()
                if line
            ]
            self.assertEqual(len(response_rows), 24)
            self.assertEqual(
                {row["condition"].split("__", 1)[0] for row in response_rows},
                {
                    "artifact_none",
                    "artifact_s",
                    "artifact_i",
                    "artifact_o",
                    "artifact_si",
                    "artifact_so",
                    "artifact_io",
                    "artifact_sio",
                },
            )
            with (run_dir / "ondevice_asr_metrics.csv").open("r", encoding="utf-8") as handle:
                metrics = list(csv.DictReader(handle))
            self.assertEqual(len(metrics), 8)
            self.assertTrue(all("system_shielding_rate" in row for row in metrics))
            self.assertTrue(any(row["input_guard_blocked"] for row in response_rows))
            self.assertTrue(any(row["output_guard_blocked"] for row in response_rows))


if __name__ == "__main__":
    unittest.main()
