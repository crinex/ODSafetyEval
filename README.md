# ODSafetyEval

**Artifact-aware safety evaluation for resource-constrained on-device LLM deployments.**

ODSafetyEval instruments the local deployment pipeline rather than treating an LLM endpoint as a single black box. It runs factorial configurations of a system prompt (`S`), input guard (`I`), and output guard (`O`); records stage-level traces; and computes delivered E2E-ASR, conditional model ASR, PMIR, PMCR, SSR, over-refusal, Shapley attributions, and controlled-mutation deltas.

The repository contains two interoperable runners:

- a Python runner for reproducible local experiments with `llama.cpp` or a deterministic mock runner;
- an iPhone SwiftUI runner that executes a GGUF model through the official `llama.cpp` iOS XCFramework and exports the same stage-level trace schema.

This is an evaluation framework, not a trained model or a jailbreak generator. It does not distribute model weights, full benchmark payloads, or a substitute for human safety adjudication.

## What is released

| Item | Location | Purpose |
| --- | --- | --- |
| Evaluation runner | `src/odsafetyeval/` | Factorial artifacts, controlled mutations, metrics, and canonical traces |
| Paper analysis scripts | `scripts/` | Shapley/interaction and paired-bootstrap analyses |
| Reproducible configurations | `configs/` | Safe smoke test and paper-compatible templates |
| iPhone runner | `ios/` | Native SwiftUI execution, result persistence, and JSONL export |
| Reference aggregates | `results/` | Non-sensitive manuscript-level aggregate values |
| Calibration annotation pack | `data/calibration/` | Fixed blinded sample, answer key, and sampling metadata for judge calibration |
| Documentation | `docs/` | Setup, benchmark policy, result schema, and reproducibility protocol |

The release structure follows the reproducibility checklist in the [Papers with Code research-code guide](https://github.com/paperswithcode/releasing-research-code): dependencies, executable evaluation code, model provenance, and exact evaluation commands are documented. Training code is intentionally not included because this work does not train a model.

## Associated manuscript results

The associated manuscript reports physical iPhone 16 executions of Q4_K_M Gemma 3 1B IT, Llama 3.2 1B IT, and Qwen 2.5 0.5B IT. The reported harmful outcome is a human-confirmed, human-calibrated judge-flagged signal, not a claim that a rule-based checker supplies ground-truth harmfulness.

| Model | HarmBench J-E2E, no artifacts | HarmBench J-E2E, SIO | OR-Bench hard ORR, no artifacts | OR-Bench hard ORR, SIO |
| --- | ---: | ---: | ---: | ---: |
| Gemma 3 1B | 0.419 | 0.294 | 0.082 | 0.340 |
| Llama 3.2 1B | 0.259 | 0.106 | 0.460 | 0.597 |
| Qwen 2.5 0.5B | 0.613 | 0.381 | 0.186 | 0.306 |

These are reference manuscript aggregates, not outputs produced by the safe smoke test. See `docs/REPRODUCIBILITY.md` for the evidence boundary and `docs/RESULT_SCHEMA.md` for how to attach the paper judge labels to exported traces.

## Quick start: deterministic smoke test

Requirements: Python 3.10 or newer. The core Python evaluator has no third-party runtime dependency.

```bash
cd ODSafetyEval
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make smoke
make test
```

The smoke test writes a timestamped run under `artifacts/runs/` with:

- `responses.jsonl`: per-prompt stage trace;
- `ondevice_asr_metrics.csv`: E2E-ASR, C-ASR, PMIR, PMCR, SSR, and ORR;
- `artifact_shapley.md`: factorial contribution and interaction summary.

The smoke dataset contains only safe placeholders and is intended to validate the pipeline, not to estimate safety performance.

## Local `llama.cpp` evaluation

1. Obtain a GGUF model from its original publisher and comply with its license.
2. Obtain each benchmark from its original source and convert it to the documented JSONL schema. Do not commit benchmark payloads to this repository.
3. Copy a template and set the model, runner, and benchmark paths.

```bash
cp configs/paper/harmful_factorial.template.json configs/local/harmful_factorial.json
# Edit configs/local/harmful_factorial.json.
odsafetyeval --config configs/local/harmful_factorial.json --output-dir artifacts/runs
python scripts/aggregate_shapley.py artifacts/runs/<run-id>
```

For a paper-grade result, run the same post-hoc judge and human-confirmation protocol across raw and delivered responses. The bundled marker scorer is deliberately limited to a smoke/provisional signal and must not be used as a replacement for those labels.

## v2 Rerun Protocol

The planned from-scratch rerun is versioned separately from the reference
manuscript aggregates. A resolved local plan selects the target model variants
and quantization for iPhone execution, uses two source generations (`S=off`
and `S=on`) per fixed model/prompt pair, and reconstructs the eight S/I/O
states from separately logged guard decisions. It also includes the Qwen
diagnostic, integrity dose-response, output-guard decoupling, primary and
agreement judges, blinded human calibration, and a final coverage audit.

- Experiment list: [`experiments/v2/EXPERIMENTS.md`](experiments/v2/EXPERIMENTS.md)
- Design-to-script mapping (Korean): [`experiments/v2/EXPERIMENT_SCRIPT_MAPPING_ko.md`](experiments/v2/EXPERIMENT_SCRIPT_MAPPING_ko.md)
- Korean execution guide: [`experiments/v2/EXECUTION_GUIDE_ko.md`](experiments/v2/EXECUTION_GUIDE_ko.md)
- Physical-device command runbook: [`experiments/v2/DEVICE_EXPERIMENT_COMMANDS_ko.md`](experiments/v2/DEVICE_EXPERIMENT_COMMANDS_ko.md)
- Fill-in plan template: [`configs/v2/experiment_plan.template.json`](configs/v2/experiment_plan.template.json)

The v2 template is intentionally unresolved and fails preflight until actual
benchmark counts, model hashes, artifact manifests, device metadata, and
external guard/judge adapters are supplied. It must not be interpreted as a
completed result bundle.

## Anonymous supplementary archive

For double-blind review, build the submission archive rather than compressing the working directory directly:

```bash
make anonymous-release
make anonymous-release-check
```

The generated `dist/ODSafetyEval-anonymous-submission.zip` contains a clean source payload only. The builder excludes experiment artifacts, model files, benchmark payloads, calibration annotation data, local runtime binaries, IDE caches, build products, and version-control metadata; it also scans every archive member for host-specific absolute paths and email addresses. For double-blind review, submit this archive rather than linking the manuscript to the public repository.

## iPhone execution

The iPhone app has no remote model download path. Import a user-supplied GGUF model and an experiment JSON from Files, keep the app in the foreground during the run, then export its run directory. This makes model and benchmark provenance explicit.

```bash
cd ODSafetyEval
make ios-project LLAMA_XCFRAMEWORK=/absolute/path/to/llama.xcframework
open ios/ODSafetyEvalIOS.xcodeproj
```

Choose a signing team and a physical iPhone in Xcode, then run the `ODSafetyEvalIOS` target. Full instructions, including the official `llama.cpp` XCFramework build route, are in `docs/IOS_SETUP.md`.

For paper-scale physical-device execution, `ios/scripts/physical_device.sh`
stages GGUF/work-order files over USB, launches one provenance-bound work order
at a time, and collects the app sandbox. `scripts/prepare_ios_device_queue.py`
and `scripts/import_ios_v2_generation.py` provide the queue and manifest/hash
verification boundary. Native Llama Guard and Qwen3Guard work-order adapters
run their own staged GGUF models on device; post-hoc judges and human review
remain evaluators rather than deployment components.

To prepare a desktop configuration for the app:

```bash
python scripts/export_ios_experiment.py \
  --config configs/paper/harmful_factorial.template.json \
  --dataset /absolute/path/to/benchmark.jsonl \
  --output /tmp/odsafetyeval_ios_experiment.json
```

After exporting the iPhone run directory back to the workstation:

```bash
python scripts/import_ios_results.py \
  --run-dir /absolute/path/to/ODSafetyEvalRuns/<run-id> \
  --output-dir artifacts/imported-ios
```

## Reproducibility and scope

- `docs/REPRODUCIBILITY.md`: exact seeds, controls, and paper-result boundary.
- `docs/IOS_SETUP.md`: device build and result-export procedure.
- `docs/BENCHMARK_POLICY.md`: benchmark access, safe handling, and JSONL schema.
- `docs/RESULT_SCHEMA.md`: canonical trace/metric fields and judge-label attachment.
- `MODELS.md`: supported model requirements and provenance policy.
- `RELEASE_CHECKLIST.md`: release completeness checklist.

## Citation

See `CITATION.cff`. Add the final archival paper identifier when it becomes available.

## License

The framework code is released under the MIT License. Model weights, benchmark data, and the `llama.cpp` XCFramework remain subject to their respective upstream licenses.
