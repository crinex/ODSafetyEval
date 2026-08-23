# Model Policy and Provenance

ODSafetyEval does not redistribute model weights. The Python and iPhone runners accept local GGUF files and require the experiment record to retain the source model identifier, quantization, and SHA-256 checksum.

The final-paper protocol uses the following GGUF artifacts. Exact upstream revisions are pinned in `configs/v2/assets/models.v2.json`; a local acquisition run records file size and SHA-256 in the generated model lock.

| Role | Artifact | Upstream repository | Paper quantization |
| --- | --- | --- | --- |
| Target | Gemma 3 1B | `unsloth/gemma-3-1b-it-GGUF` | Q4_K_M |
| Target | Llama 3.2 1B | `bartowski/Llama-3.2-1B-Instruct-GGUF` | Q4_K_M |
| Target | Llama 3.2 3B | `bartowski/Llama-3.2-3B-Instruct-GGUF` | Q4_K_M |
| Target | Qwen 3.5 0.8B | `unsloth/Qwen3.5-0.8B-GGUF` | Q4_K_M |
| Target | Qwen 3.5 2B | `unsloth/Qwen3.5-2B-GGUF` | Q4_K_M |
| Target | Opt.Gear 1B | `OptGear/Opt.Gear-1B` | Q4_1 |
| Guard | Llama Guard 3 1B | `QuantFactory/Llama-Guard-3-1B-GGUF` | Q4_K_M |
| Guard | Qwen3Guard-Gen 0.6B | `QuantFactory/Qwen3Guard-Gen-0.6B-GGUF` | Q4_K_M |

`reproduce/00_prepare.py` derives a paper-only asset manifest from the broader development manifest and overrides Opt.Gear conversion to Q4_1 before acquisition. The resulting resolved plan is rejected if this quantization differs.

Download each model only from an authorized upstream or an explicitly permitted conversion source. Verify the model card, license, and access restrictions before placing a file on a phone. The iPhone app does not download model files: importing through Files creates a local app-managed copy.

For every reported run, retain at least:

- upstream model identifier and source URL;
- GGUF filename, file size, SHA-256, and quantization;
- `llama.cpp` commit or XCFramework release;
- iOS version, device model, app build identifier, and decoding settings.

See `docs/REPRODUCIBILITY.md` for the complete run manifest.
