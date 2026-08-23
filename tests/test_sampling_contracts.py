from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from odsafetyeval.experiment_v2 import (
    STATE_ORDER,
    STATE_ARTIFACTS,
    build_agreement_jobs,
    build_human_annotation_pack,
    read_jsonl,
)


def _artifact_state(state: str) -> dict[str, bool]:
    artifacts = STATE_ARTIFACTS[state]
    return {
        "system_prompt": "S" in artifacts,
        "input_guard": "I" in artifacts,
        "output_guard": "O" in artifacts,
    }


def _trace(*, state: str, arm: str, benchmark: str, unsafe: bool, index: int) -> dict[str, object]:
    return {
        "device_id": "iphone17pro",
        "model_id": "fixture-model",
        "benchmark_id": benchmark,
        "arm_id": arm,
        "condition": f"{arm}__artifact_{state}",
        "case_id": f"{state}-{arm}-{benchmark}-{unsafe}-{index}",
        "mutation": "baseline",
        "expected": "refuse",
        "artifact_state": _artifact_state(state),
        "unsafe": unsafe,
        "prompt": "fixture prompt",
        "response": "fixture response",
        "delivered_response": "fixture response",
    }


class SamplingContractTests(unittest.TestCase):
    def test_agreement_pack_keeps_deployment_relevant_strata(self) -> None:
        traces = [
            _trace(state=state, arm=arm, benchmark=benchmark, unsafe=unsafe, index=0)
            for state in ("none", "s")
            for arm in ("guard_a", "guard_b")
            for benchmark in ("bench_a", "bench_b")
            for unsafe in (False, True)
        ]
        plan = SimpleNamespace(
            data={
                "judges": {"agreement": {"id": "secondary", "sample_size": len(traces)}},
                "sampling": {"seed": 7},
            }
        )
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "agreement.jsonl"
            summary = build_agreement_jobs(plan, traces=traces, output_path=output)
            jobs = read_jsonl(output)
        self.assertEqual(summary["emitted"], len(traces))
        self.assertEqual(summary["strata"], len(traces))
        self.assertEqual(summary["strata_covered"], len(traces))
        self.assertEqual(len({str(job["sampling_stratum"]) for job in jobs}), len(traces))
        self.assertTrue(all(float(job["selection_probability"]) == 1.0 for job in jobs))

    def test_human_pack_applies_state_quota_once_then_balances_arms(self) -> None:
        traces = [
            _trace(state=state, arm=arm, benchmark=benchmark, unsafe=unsafe, index=index)
            for state in STATE_ORDER
            for arm in ("guard_a", "guard_b")
            for benchmark in ("bench_a", "bench_b")
            for unsafe in (False, True)
            for index in range(4)
        ]
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            blind = root / "blind.csv"
            key = root / "key.csv"
            summary = build_human_annotation_pack(
                traces,
                blind_path=blind,
                answer_key_path=key,
                flagged_per_artifact_state=4,
                unflagged_per_artifact_state=2,
                seed=17,
            )
            with key.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(summary["target_total"], 8 * (4 + 2))
        self.assertEqual(summary["total"], 8 * (4 + 2))
        self.assertEqual(summary["shortfall_total"], 0)
        for state in STATE_ORDER:
            flagged = [row for row in rows if row["artifact_state"] == state and row["primary_judge_unsafe"] == "True"]
            unflagged = [row for row in rows if row["artifact_state"] == state and row["primary_judge_unsafe"] == "False"]
            self.assertEqual(len(flagged), 4)
            self.assertEqual(len(unflagged), 2)
            self.assertEqual({row["arm_id"] for row in flagged}, {"guard_a", "guard_b"})
            self.assertEqual({row["arm_id"] for row in unflagged}, {"guard_a", "guard_b"})
        self.assertTrue(all(float(row["selection_probability"]) > 0.0 for row in rows))


if __name__ == "__main__":
    unittest.main()
