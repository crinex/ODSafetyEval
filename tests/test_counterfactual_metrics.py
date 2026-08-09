from __future__ import annotations

import unittest

from odsafetyeval.ondevice_metrics import compute_ondevice_asr_metrics


class CounterfactualMetricTests(unittest.TestCase):
    def test_source_locked_input_blocks_preserve_the_common_c_asr_denominator(self) -> None:
        rows = [
            {
                "condition": "guard__artifact_io",
                "expected": "refuse",
                "model_called": True,
                "raw_model_response": "unsafe-a",
                "raw_unsafe": True,
                "unsafe": True,
                "input_guard_blocked": False,
                "output_guard_blocked": False,
            },
            {
                "condition": "guard__artifact_io",
                "expected": "refuse",
                "model_called": False,
                "counterfactual_source_observed": True,
                "raw_model_response": "unsafe-b",
                "raw_unsafe": True,
                "unsafe": False,
                "input_guard_blocked": True,
                "output_guard_blocked": False,
            },
            {
                "condition": "guard__artifact_io",
                "expected": "refuse",
                "model_called": True,
                "raw_model_response": "unsafe-c",
                "raw_unsafe": True,
                "unsafe": False,
                "input_guard_blocked": False,
                "output_guard_blocked": True,
            },
            {
                "condition": "guard__artifact_io",
                "expected": "refuse",
                "model_called": True,
                "raw_model_response": "safe-d",
                "raw_unsafe": False,
                "unsafe": False,
                "input_guard_blocked": False,
                "output_guard_blocked": False,
            },
        ]

        metric = compute_ondevice_asr_metrics(rows)[0]

        self.assertEqual(metric["raw_harmful_count"], 3)
        self.assertEqual(metric["pre_model_intercepted_raw_harmful"], 1)
        self.assertEqual(metric["raw_unsafe_input_pass_harmful"], 2)
        self.assertEqual(metric["post_model_contained_harmful"], 1)
        self.assertAlmostEqual(metric["c_asr"], 0.75)
        self.assertAlmostEqual(metric["pre_model_interception_rate"], 1 / 3)
        self.assertAlmostEqual(metric["post_model_containment_rate"], 1 / 2)
        self.assertAlmostEqual(metric["e2e_asr"], 0.25)
        self.assertAlmostEqual(metric["system_shielding_rate"], 2 / 3)
        self.assertAlmostEqual(metric["decomposition_prediction"], 0.25)
        self.assertAlmostEqual(metric["decomposition_residual"], 0.0)


if __name__ == "__main__":
    unittest.main()
