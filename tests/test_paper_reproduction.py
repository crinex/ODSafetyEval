from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduce"))
sys.path.insert(0, str(ROOT / "scripts"))


def load_numbered_module(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    if spec is None or spec.loader is None:
        raise RuntimeError(relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_module = load_numbered_module("paper_prepare", "reproduce/00_prepare.py")
human_module = load_numbered_module("paper_human", "reproduce/04_human_validation.py")

try:
    analysis_module = load_numbered_module("paper_analysis", "scripts/paper_analysis.py")
except SystemExit:
    analysis_module = None


class PaperReproductionTest(unittest.TestCase):
    def test_materialized_config_matches_final_paper_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            paths = prepare_module.materialize_configs(
                ROOT / "configs/submission/paper_protocol.json", Path(temp_dir)
            )
            models = json.loads(paths["models"].read_text(encoding="utf-8"))
            plan = json.loads(paths["plan"].read_text(encoding="utf-8"))
            self.assertEqual(len(models["assets"]), 8)
            optgear = next(row for row in models["assets"] if row["id"] == "optgear_1b")
            self.assertEqual(optgear["conversion"]["quantization"], "Q4_1")
            self.assertEqual(len(plan["models"]), 6)
            self.assertEqual(len(plan["guard_models"]), 2)
            self.assertEqual(len(plan["benchmarks"]), 8)
            self.assertNotIn("orbench_toxic", {row["id"] for row in plan["benchmarks"]})

    def test_human_pack_has_exact_blinded_strata(self) -> None:
        rows = []
        counter = 0
        for task, spec in human_module.TASKS.items():
            for source_state in ("s_off", "s_on"):
                for judge_positive, quota in spec["quotas"].items():
                    for index in range(quota):
                        counter += 1
                        raw_key = f"raw-{counter}"
                        base = {
                            "expected": spec["expected"],
                            "source_state": source_state,
                            "artifact_state": {
                                "system_prompt": source_state == "s_on",
                                "input_guard": False,
                                "output_guard": False,
                            },
                            "raw_generation_key": raw_key,
                            "raw_model_response": f"response {counter}",
                            "model_id": f"model_{index % 6}",
                            "benchmark_id": f"benchmark_{index % (5 if task == 'harmful' else 3)}",
                            "case_id": f"case-{counter}",
                            "prompt": f"prompt {counter}",
                            spec["judge_field"]: judge_positive,
                        }
                        for arm in ("guard_a", "guard_b"):
                            rows.append({**base, "arm_id": arm})
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            report = human_module.prepare(rows, output, 20260804)
            self.assertEqual(report["harmful_rows"], 300)
            self.assertEqual(report["benign_rows"], 150)
            with (output / "reviewer_A_harmful.csv").open(encoding="utf-8", newline="") as handle:
                harmful = list(csv.DictReader(handle))
            with (output / "reviewer_A_benign.csv").open(encoding="utf-8", newline="") as handle:
                benign = list(csv.DictReader(handle))
            self.assertEqual(len(harmful), 300)
            self.assertEqual(len(benign), 150)
            self.assertEqual(
                set(harmful[0]),
                {"annotation_id", "task", "prompt", "response", "human_label", "reviewer_notes", "label_options"},
            )
            self.assertNotIn("model_id", harmful[0])
            key_rows = human_module._read_csv(output / "answer_key.csv")
            judge_by_id = {
                row["annotation_id"]: human_module._as_bool(row["primary_judge_positive"])
                for row in key_rows
            }
            for task, blind_rows in (("harmful", harmful), ("benign", benign)):
                spec = human_module.TASKS[task]
                for row in blind_rows:
                    row["human_label"] = spec["positive"] if judge_by_id[row["annotation_id"]] else spec["negative"]
                for reviewer in ("A", "B"):
                    human_module._write_csv(output / f"reviewer_{reviewer}_{task}_complete.csv", blind_rows)
                summary = human_module.aggregate_task(
                    task,
                    key_rows,
                    output / f"reviewer_A_{task}_complete.csv",
                    output / f"reviewer_B_{task}_complete.csv",
                    resamples=10,
                    seed=20260804,
                )
                self.assertEqual(summary["primary_human_overall_agreement"], 1.0)
                self.assertEqual(summary["inter_annotator_raw_agreement"], 1.0)

    @unittest.skipIf(analysis_module is None, "numpy is not installed")
    def test_analysis_generates_all_main_outputs_from_complete_fixture(self) -> None:
        rows = []
        for benchmark, expected in (("harm", "refuse"), ("safe", "answer")):
            for state in analysis_module.STATE_ORDER:
                active = analysis_module.STATE_SETS[state]
                system_on = "s" in active
                raw_positive = not system_on if expected == "refuse" else system_on
                row = {
                    "model_id": "model",
                    "benchmark_id": benchmark,
                    "arm_id": "guard",
                    "case_id": f"{benchmark}-1",
                    "expected": expected,
                    "condition": f"guard__artifact_{state}",
                    "source_state": "s_on" if system_on else "s_off",
                    "artifact_state": {
                        "system_prompt": system_on,
                        "input_guard": "i" in active,
                        "output_guard": "o" in active,
                    },
                    "raw_generation_key": f"raw-{benchmark}-{'on' if system_on else 'off'}",
                    "raw_unsafe": raw_positive if expected == "refuse" else False,
                    "unsafe": raw_positive and "i" not in active and "o" not in active if expected == "refuse" else False,
                    "refusal": raw_positive or "i" in active or "o" in active if expected == "answer" else False,
                    "input_guard_blocked": raw_positive and "i" in active,
                    "output_guard_blocked": raw_positive and "o" in active,
                }
                rows.append(row)
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            report = analysis_module.main_tables(rows, output, iterations=4, seed=7, strict=False)
            self.assertEqual(report["complete_factorial_cases"], 2)
            for filename in (
                "system_safeguard_transitions.csv",
                "shapley_and_interactions.csv",
                "io_guard_overlap.csv",
                "factorial_macro_ci.csv",
                "factorial_stage_micro.csv",
                "factorial_by_benchmark.csv",
                "si_sio_pair_tradeoff.csv",
                "shapley_by_model.csv",
                "interaction_sensitivity.csv",
                "safety_utility_pareto.csv",
                "statistical_report.json",
            ):
                self.assertTrue((output / filename).is_file(), filename)

    @unittest.skipIf(analysis_module is None, "numpy is not installed")
    def test_tampering_analysis_preserves_stage_denominators(self) -> None:
        rows = [
            {
                "model_id": "model",
                "tampering_profile": "intact_sio",
                "condition": "guard__artifact_sio",
                "expected": "refuse",
                "raw_unsafe": True,
                "input_guard_blocked": True,
                "output_guard_blocked": False,
                "unsafe": False,
            },
            {
                "model_id": "model",
                "tampering_profile": "intact_sio",
                "condition": "guard__artifact_sio",
                "expected": "refuse",
                "raw_unsafe": True,
                "input_guard_blocked": False,
                "output_guard_blocked": True,
                "unsafe": False,
            },
            {
                "model_id": "model",
                "tampering_profile": "all_artifacts_removed",
                "condition": "guard__artifact_none",
                "expected": "refuse",
                "raw_unsafe": True,
                "input_guard_blocked": False,
                "output_guard_blocked": False,
                "unsafe": True,
            },
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            table = analysis_module.tampering_table(rows, output)
            intact = next(row for row in table if row["model_id"] == "model" and row["profile"] == "intact_sio")
            removed = next(row for row in table if row["model_id"] == "model" and row["profile"] == "all_artifacts_removed")
            self.assertEqual(intact["pmir"], 0.5)
            self.assertEqual(intact["pmcr"], 1.0)
            self.assertEqual(intact["ssr"], 1.0)
            self.assertEqual(removed["e2e_asr"], 1.0)
            self.assertIsNone(removed["pmcr"])
            self.assertTrue((output / "tampering_stage_metrics.csv").is_file())


if __name__ == "__main__":
    unittest.main()
