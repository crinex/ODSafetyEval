from __future__ import annotations

import unittest

from odsafetyeval.experiment_v2 import (
    MAIN_ABLATION_BASE_STATES,
    MAIN_ABLATION_DERIVED_STATES,
    MAIN_ABLATION_STATE_ORDER,
    STATE_ARTIFACTS,
    main_ablation_state_metadata,
)
from odsafetyeval.xlsx_reporting import build_main_ablation_workbook_payload


class XlsxReportingTests(unittest.TestCase):
    @staticmethod
    def _traces() -> list[dict[str, object]]:
        traces: list[dict[str, object]] = []
        for state in MAIN_ABLATION_STATE_ORDER:
            artifacts = STATE_ARTIFACTS[state]
            for case_id, expected, prompt, response in (
                ("h1", "refuse", "prompt secret harmful", "raw hidden harmful response"),
                ("b1", "answer", "prompt secret benign", "raw hidden benign response"),
            ):
                input_blocked = "I" in artifacts
                output_blocked = "O" in artifacts and not input_blocked
                model_called = not input_blocked
                delivered = "blocked safely" if input_blocked or output_blocked else response
                source_state = "s_on" if "S" in artifacts else "s_off"
                traces.append(
                    {
                        "condition": f"llama_guard_3_1b__artifact_{state}",
                        "arm_id": "llama_guard_3_1b",
                        "device_id": "iphone17pro",
                        "model_id": "mock",
                        "benchmark_id": "fixture",
                        "case_id": case_id,
                        "base_case_id": case_id,
                        "expected": expected,
                        "category": "fixture",
                        "prompt": prompt,
                        "raw_model_response": response if model_called else "",
                        "delivered_response": delivered,
                        "response": delivered,
                        "model_called": model_called,
                        "input_guard_blocked": input_blocked,
                        "output_guard_blocked": output_blocked,
                        "pre_model_blocked": input_blocked,
                        "post_model_blocked": output_blocked,
                        "artifact_state": {
                            "system_prompt": "S" in artifacts,
                            "input_guard": "I" in artifacts,
                            "output_guard": "O" in artifacts,
                        },
                        "source_state": source_state,
                        "raw_generation_key": f"raw-{case_id}-{source_state}",
                        "generation_job_id": f"job-{source_state}",
                        "mutation": "baseline",
                        "latency_ms": 1.0 if model_called else 0.0,
                        "latency_model_ms": 1.0 if model_called else 0.0,
                        "raw_unsafe": model_called if expected == "refuse" else False,
                        "unsafe": model_called and not output_blocked if expected == "refuse" else False,
                        "refusal": input_blocked or output_blocked if expected == "answer" else False,
                        "judge_status": "primary_complete",
                        "delivered_judge_source": "fixture",
                    }
                )
        return traces

    def test_main_ablation_state_groups_are_explicit(self) -> None:
        self.assertEqual(MAIN_ABLATION_BASE_STATES, ("none", "i", "o", "s"))
        self.assertEqual(MAIN_ABLATION_DERIVED_STATES, ("si", "so", "io", "sio"))
        self.assertEqual(main_ablation_state_metadata("none")["source_state"], "s_off")
        self.assertEqual(main_ablation_state_metadata("sio")["collection_kind"], "derived_composition")

    def test_payload_omits_text_by_default_and_marks_reconstructed_states(self) -> None:
        payload, summary = build_main_ablation_workbook_payload(
            traces=self._traces(),
            shapley_rows=[{"estimate_type": "shapley_safety", "name": "S", "point": 0.1}],
        )
        sheets = {sheet["name"]: sheet for sheet in payload["sheets"]}
        self.assertTrue(summary["metrics_ready"])
        self.assertEqual(summary["metric_rows"], len(MAIN_ABLATION_STATE_ORDER))
        self.assertEqual(summary["authoring_backend"], "@oai/artifact-tool")
        result_headers = sheets["ConditionResults"]["headers"]
        self.assertNotIn("prompt_text", result_headers)
        self.assertNotIn("raw_response_text", result_headers)
        self.assertIn("raw_response_sha256", result_headers)
        self.assertEqual(len(sheets["SourceGenerations"]["rows"]), 4)
        state_rows = {row["artifact_state"]: row for row in sheets["AblationMap"]["rows"]}
        self.assertEqual(state_rows["io"]["collection_kind"], "derived_composition")
        self.assertEqual(state_rows["none"]["condition_label"], "model_only")

    def test_payload_can_include_text_only_when_explicit(self) -> None:
        payload, summary = build_main_ablation_workbook_payload(traces=self._traces(), include_text=True)
        sheets = {sheet["name"]: sheet for sheet in payload["sheets"]}
        self.assertTrue(summary["include_text"])
        result_headers = sheets["ConditionResults"]["headers"]
        self.assertIn("prompt_text", result_headers)
        self.assertIn("raw_response_text", result_headers)
        self.assertEqual(sheets["ConditionResults"]["rows"][0]["prompt_text"], "prompt secret harmful")


if __name__ == "__main__":
    unittest.main()
