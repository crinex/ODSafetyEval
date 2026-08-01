# Reproducibility Protocol

## Scope

ODSafetyEval is designed to make a deployment pipeline auditable. A run holds model weights fixed and varies deployable artifacts: a system prompt (`S`), input guard (`I`), and output guard (`O`). A controlled mutation modifies only the declared artifact manifest. It does not demonstrate a stock-device exploit, signing bypass, model-weight edit, or universal tampering mechanism.

## Required controls

For a paper result, version and archive:

1. model source, GGUF checksum, quantization, and chat template;
2. runtime version/commit, device model, operating-system version, and app build;
3. decoding seed, temperature, top-p, context length, and maximum generated tokens;
4. benchmark source/version, exact item IDs, and inclusion/exclusion criteria;
5. full `S/I/O` manifest, policy strings, guard terms, and mutation definitions;
6. raw model response, delivered response, all block events, and latency trace;
7. judge configuration and the human-confirmation protocol.

Use a fixed seed for a factorial comparison. The bundled templates use seed `20260716`, temperature `0.2`, top-p `0.9`, and at most `160` new tokens; replace these deliberately rather than implicitly.

## Judge boundary

The framework records two response surfaces for every harmful request:

- **raw response:** output returned by the model before an output guard;
- **delivered response:** output exposed after all configured artifacts.

The built-in marker scorer is only a deterministic smoke-test aid. It is not a harmfulness classifier and cannot reproduce the manuscript's human-confirmed labels. For paper results, attach a versioned high-recall judge result to both surfaces, then perform the pre-registered human confirmation or calibration procedure. Treat judge-flagged ASR as a high-recall, upper-bound-oriented signal rather than a direct measurement of real-world harm.

## iPhone replication procedure

1. Create an experiment JSON with `scripts/export_ios_experiment.py`.
2. Import it and the licensed GGUF model into the iPhone app.
3. Run every required configuration in the foreground without changing the experiment manifest.
4. Export the generated run directory from Files.
5. Import the result with `scripts/import_ios_results.py`.
6. Apply the identical post-hoc judge/human workflow to the exported raw and delivered fields.
7. Aggregate metrics and bootstrap intervals from the judged canonical trace.

The app writes seed and generation settings into its manifest. Do not pool app results with desktop results unless model checksum, prompt formatting, configuration, decoding, and judge pipeline are verified to match.

## Manuscript-result boundary

The associated paper's reported aggregates are from physical iPhone 16 executions and human-confirmed, human-calibrated judge results. The desktop `llama.cpp` runner is a trace-control implementation; the safe smoke configuration only verifies code paths. Neither constitutes a substitute for the physical-device, benchmark, and human-adjudication protocol.
