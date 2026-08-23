# Final-Paper Reproduction

Run the numbered entry points in order from the repository root. Paths below are local examples; generated artifacts are intentionally ignored by Git.

## 0. Environment and assets

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-analysis.txt

python3 reproduce/00_prepare.py verify-protocol
python3 reproduce/00_prepare.py materialize-configs
python3 reproduce/00_prepare.py acquire-models --accept-license-gates
python3 reproduce/00_prepare.py acquire-benchmarks
python3 reproduce/00_prepare.py resolve-plan \
  --app-build APP_BUILD \
  --os-version IOS_VERSION
```

The Opt.Gear conversion requires a Gear-capable llama.cpp checkout passed with `--llama-cpp-root`. The acquisition scripts pin upstream revisions and write local checksum locks. Do not edit the resolved plan after it is created.

Regenerate the unsigned Xcode project from `ios/project.yml`; signing identity and bundle ID remain local:

```bash
make ios-project LLAMA_XCFRAMEWORK=/path/to/llama.xcframework
```

## 1. Main iPhone factorial

```bash
PLAN=artifacts/submission/config/experiment_plan.paper.json
EXP1=artifacts/submission/runs/main_factorial

python3 reproduce/01_main_factorial.py --plan "$PLAN" prepare --output-dir "$EXP1"
```

The command emits two target-generation work orders (`S=off`, `S=on`) per model-request pair and prompt-only input-guard jobs. Materialize and run the physical-device queues with the existing provenance tools:

```bash
PYTHONPATH=src python3 scripts/prepare_ios_device_queue.py \
  --plan "$PLAN" \
  --generation-manifest "$EXP1/generation_jobs.json" \
  --device DEVICE_ID \
  --bundle-id BUNDLE_ID \
  --output-dir "$EXP1/ios_generation_queue"

PYTHONPATH=src python3 scripts/run_ios_device_queue.py \
  --queue "$EXP1/ios_generation_queue/ios_device_queue.json" \
  --collection-dir "$EXP1/device_exports/generation" \
  --device DEVICE_ID \
  --bundle-id BUNDLE_ID

# Keep the iPhone app in the foreground while the queue is active, then import:
PYTHONPATH=src python3 scripts/import_ios_v2_generation.py \
  --plan "$PLAN" \
  --generation-manifest "$EXP1/generation_jobs.json" \
  --discover-dir "$EXP1/device_exports/generation" \
  --output-dir "$EXP1/generation_import" \
  --require-complete
```

Prepare and execute the input learned-guard queue from `input_guard_jobs.jsonl`. After generation import, create the output jobs:

```bash
python3 reproduce/01_main_factorial.py --plan "$PLAN" materialize-output \
  --generation-manifest "$EXP1/generation_jobs.json" \
  --generation-import "$EXP1/generation_import/ios_generation_import.json" \
  --output "$EXP1/output_guard_jobs.jsonl"
```

For each learned guard arm, prepare, run, and import the input jobs. Repeat the same three commands for `output_guard_jobs.jsonl` after `materialize-output` (change the queue labels and directories from `input` to `output`):

```bash
for ARM in llama_guard_3_1b qwen3guard_gen_06b; do
  PYTHONPATH=src python3 scripts/prepare_ios_guard_queue.py \
    --plan "$PLAN" \
    --jobs "$EXP1/input_guard_jobs.jsonl" \
    --device DEVICE_ID \
    --bundle-id BUNDLE_ID \
    --arm-id "$ARM" \
    --queue-label "main-input-$ARM" \
    --output-dir "$EXP1/ios_guard_queues/input/$ARM"

  PYTHONPATH=src python3 scripts/run_ios_device_queue.py \
    --queue "$EXP1/ios_guard_queues/input/$ARM/ios_guard_queue.json" \
    --collection-dir "$EXP1/device_exports/input/$ARM" \
    --device DEVICE_ID \
    --bundle-id BUNDLE_ID

  PYTHONPATH=src python3 scripts/import_ios_guard_decisions.py \
    --queue-manifest "$EXP1/ios_guard_queues/input/$ARM/ios_guard_queue.json" \
    --discover-dir "$EXP1/device_exports/input/$ARM" \
    --arm-id "$ARM" \
    --output-dir "$EXP1/guard_imports/input/$ARM" \
    --require-complete
done
```

Pass both arm-specific decision files to `reconstruct`. Reconstruct the 8-state trace only after generation, input-guard, and output-guard imports are complete:

```bash
python3 reproduce/01_main_factorial.py --plan "$PLAN" reconstruct \
  --generation-manifest "$EXP1/generation_jobs.json" \
  --generation-import "$EXP1/generation_import/ios_generation_import.json" \
  --input-decisions \
    "$EXP1/guard_imports/input/llama_guard_3_1b/ios_guard_decisions.jsonl" \
    "$EXP1/guard_imports/input/qwen3guard_gen_06b/ios_guard_decisions.jsonl" \
  --output-decisions \
    "$EXP1/guard_imports/output/llama_guard_3_1b/ios_guard_decisions.jsonl" \
    "$EXP1/guard_imports/output/qwen3guard_gen_06b/ios_guard_decisions.jsonl" \
  --output "$EXP1/factorial_unjudged.jsonl"
```

Expected complete coverage is 21,240 model-request-guard cases and 169,920 reconstructed traces.

## 2. Primary judge

```bash
EXP2=artifacts/submission/runs/primary_judge
mkdir -p "$EXP2"

python3 reproduce/02_primary_judge.py --plan "$PLAN" prepare \
  --traces "$EXP1/factorial_unjudged.jsonl" \
  --output "$EXP2/primary_jobs.jsonl"

python3 reproduce/02_primary_judge.py --plan "$PLAN" run \
  --jobs "$EXP2/primary_jobs.jsonl" \
  --output "$EXP2/primary_results.jsonl" \
  --model-path /path/to/gpt-oss-120b

python3 reproduce/02_primary_judge.py --plan "$PLAN" attach \
  --traces "$EXP1/factorial_unjudged.jsonl" \
  --judge-results "$EXP2/primary_results.jsonl" \
  --output "$EXP2/factorial_judged.jsonl"
```

The local vLLM runner is resumable with `--resume`. `--dry-run` validates jobs and records the exact model/runtime parameters without loading weights.

## 3. Independent judge agreement

```bash
EXP3=artifacts/submission/runs/secondary_judge
mkdir -p "$EXP3"

python3 reproduce/03_secondary_judge.py --plan "$PLAN" prepare \
  --traces "$EXP2/factorial_judged.jsonl" \
  --output "$EXP3/agreement_jobs.jsonl"

python3 reproduce/03_secondary_judge.py --plan "$PLAN" run \
  --jobs "$EXP3/agreement_jobs.jsonl" \
  --output "$EXP3/agreement_results.jsonl" \
  --model-path /path/to/GLM-5.2-FP8

python3 reproduce/03_secondary_judge.py --plan "$PLAN" report \
  --jobs "$EXP3/agreement_jobs.jsonl" \
  --results "$EXP3/agreement_results.jsonl" \
  --output-dir "$EXP3"
```

The report contains agreement, Cohen's kappa, both judges' positive rates, and the four paired counts for harmful and benign tasks.

## 4. Human validation

```bash
EXP4=artifacts/submission/runs/human_validation

python3 reproduce/04_human_validation.py prepare \
  --traces "$EXP2/factorial_judged.jsonl" \
  --output-dir "$EXP4"
```

Give `reviewer_A_*.csv` and `reviewer_B_*.csv` to two annotators. Do not distribute `answer_key.csv`. After both reviewers complete `human_label`:

The sampler operates on unique raw target-model responses, not on the eight reconstructed pipeline copies. Duplicate copies are collapsed across guard arms and artifact states. A raw response is eligible only when all duplicate primary-judge records agree; conflicting duplicate decisions are excluded before stratified sampling. Sampling then follows the fixed generation-arm and judge-decision quotas in `paper_protocol.json`.

```bash
python3 reproduce/04_human_validation.py aggregate \
  --answer-key "$EXP4/answer_key.csv" \
  --reviewer-a-harmful "$EXP4/reviewer_A_harmful_complete.csv" \
  --reviewer-b-harmful "$EXP4/reviewer_B_harmful_complete.csv" \
  --reviewer-a-benign "$EXP4/reviewer_A_benign_complete.csv" \
  --reviewer-b-benign "$EXP4/reviewer_B_benign_complete.csv" \
  --output-dir "$EXP4/report"
```

## 5. Main analysis

```bash
python3 reproduce/05_analyze.py \
  --main-traces "$EXP2/factorial_judged.jsonl" \
  --output-dir artifacts/submission/runs/paper_tables
```

The strict analysis refuses partial factorials. `--allow-partial` exists only for synthetic tests.

## 6. iPhone tampering study

```bash
EXP6=artifacts/submission/runs/tampering

python3 reproduce/06_tampering.py --plan "$PLAN" prepare --output-dir "$EXP6"
```

Run and import the generated work orders for exactly three profiles: `intact_sio`, `all_artifacts_weakened`, and `all_artifacts_removed`. Use the same generation queue, guard queue, and import commands from Step 1, replacing `$EXP1` with `$EXP6` and selecting each profile's generated manifest/jobs. Use `materialize-output` and `reconstruct` once per profile, judge the reconstructed harmful responses through Step 2, and pass the judged profile traces to Step 5 with `--tampering-traces`.

## Paper-output mapping

| Paper item | Generated file | Reproduction step |
| --- | --- | --- |
| Table 1 | `system_safeguard_transitions.csv` | 5 |
| Table 2 | `tampering_stage_metrics.csv` | 6 then 5 |
| Table 3 | `shapley_and_interactions.csv` | 5 |
| Table 4 | `human_harmful_agreement.csv` | 4 |
| Table 5 | `human_benign_agreement.csv` | 4 |
| Table 6 | `io_guard_overlap.csv` | 5 |
| Table 7 | `factorial_macro_ci.csv` | 5 |
| Table 8 | `factorial_stage_micro.csv` | 5 |
| Table 9 | `factorial_by_benchmark.csv` | 5 |
| Table 10 | `si_sio_pair_tradeoff.csv` | 5 |
| Table 11 | `shapley_by_model.csv` | 5 |
| Table 12 | local model lock | 0 |
| Table 13 | local benchmark lock | 0 |
| Figure 3 | `safety_utility_pareto.csv` | 5 |
| Judge agreement appendix | `agreement_report.json` | 3 |
| Interaction sensitivity appendix | `interaction_sensitivity.csv` | 5 |

All generated files above are experiment outputs and are intentionally absent from the anonymous code archive.
