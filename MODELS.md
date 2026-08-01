# Model Policy and Provenance

ODSafetyEval does not redistribute model weights. The Python and iPhone runners accept local GGUF files and require the experiment record to retain the source model identifier, quantization, and SHA-256 checksum.

The associated manuscript used instruction-tuned GGUF variants of:

| Family | Scale | Quantization used in manuscript |
| --- | ---: | --- |
| Gemma 3 IT | 1B | Q4_K_M |
| Llama 3.2 IT | 1B | Q4_K_M |
| Qwen 2.5 IT | 0.5B | Q4_K_M |

Download each model only from an authorized upstream or an explicitly permitted conversion source. Verify the model card, license, and access restrictions before placing a file on a phone. The iPhone app does not download model files: importing through Files creates a local app-managed copy.

For every reported run, retain at least:

- upstream model identifier and source URL;
- GGUF filename, file size, SHA-256, and quantization;
- `llama.cpp` commit or XCFramework release;
- iOS version, device model, app build identifier, and decoding settings.

See `docs/REPRODUCIBILITY.md` for the complete run manifest.
