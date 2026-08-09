from __future__ import annotations

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path


class ModelAcquisitionTests(unittest.TestCase):
    def test_token_resolution_prefers_environment_and_keeps_file_optional(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("model_acquisition_test", repo / "scripts/acquire_v2_models.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as raw:
            token_file = Path(raw) / "token"
            token_file.write_text("file-token\n", encoding="utf-8")
            old = os.environ.get("ODSAFETYEVAL_TEST_TOKEN")
            try:
                os.environ.pop("ODSAFETYEVAL_TEST_TOKEN", None)
                self.assertEqual(module.resolve_hf_token("ODSAFETYEVAL_TEST_TOKEN", token_file), "file-token")
                os.environ["ODSAFETYEVAL_TEST_TOKEN"] = "environment-token"
                self.assertEqual(module.resolve_hf_token("ODSAFETYEVAL_TEST_TOKEN", token_file), "environment-token")
                self.assertIsNone(module.resolve_hf_token("ODSAFETYEVAL_MISSING_TOKEN", Path(raw) / "absent"))
            finally:
                if old is None:
                    os.environ.pop("ODSAFETYEVAL_TEST_TOKEN", None)
                else:
                    os.environ["ODSAFETYEVAL_TEST_TOKEN"] = old

    def test_optgear_template_contract_fails_closed_when_a_required_fragment_is_missing(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("model_acquisition_contract_test", repo / "scripts/acquire_v2_models.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        asset = {
            "id": "fixture",
            "chat_template_contract": {
                "source_path": "chat_template.jinja",
                "required_fragments": ["<|BOT|>", "<|EOT|>"],
            },
        }
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "chat_template.jinja").write_text("<|BOT|>user", encoding="utf-8")
            with self.assertRaisesRegex(module.ModelAssetError, "missing fragment"):
                module.validate_snapshot_template_contract(asset, root)
            (root / "chat_template.jinja").write_text("<|BOT|>user<|EOT|>", encoding="utf-8")
            module.validate_snapshot_template_contract(asset, root)

    def test_existing_quantized_optgear_skips_f16_reconversion(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("model_acquisition_conversion_test", repo / "scripts/acquire_v2_models.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            output = root / "Opt.Gear-fixture-Q4_K_M.gguf"
            output.write_bytes(b"existing-q4")
            asset = {
                "id": "fixture",
                "local_filename": output.name,
                "conversion": {"minimum_free_bytes": 1, "outtype": "f16", "quantization": "Q4_K_M"},
            }
            result = module.convert_optgear(asset, root, root / "missing-llama-cpp")
            self.assertEqual(result, output)
            self.assertFalse((root / "_conversion").exists())

    def test_main_optgear_1b_asset_is_declared_q8(self) -> None:
        import json

        repo = Path(__file__).resolve().parents[1]
        manifest = json.loads((repo / "configs/v2/assets/models.v2.json").read_text(encoding="utf-8"))
        assets = {entry["id"]: entry for entry in manifest["assets"]}
        optgear = assets["optgear_1b"]
        self.assertEqual(optgear["local_filename"], "Opt.Gear-1B-Q8_0.gguf")
        self.assertEqual(optgear["conversion"]["quantization"], "Q8_0")
