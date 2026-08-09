# ODSafetyEval v2 Experiment List

This runbook implements the experiment design in `ODSafetyEval_실험설정_v2`.
It separates generation, guard decisions, judging, and human review so that
the eight `S/I/O` states are reconstructed from the correct source responses.
No script treats output-guard decisions on an `S`-off response as a decision
for the corresponding `S`-on response.

The proposed v2.1 execution order, benchmark ledger, guard-role separation,
and required implementation gates are in the [full pipeline replan](FULL_PIPELINE_REPLAN_ko.md).

For the design-document section, exact implementation entry point, shared
iPhone queue/import path, and expected artifact for every experiment, see the
[Korean experiment-to-script mapping](EXPERIMENT_SCRIPT_MAPPING_ko.md).

| ID | Script | Purpose | Main output | Gate before the next stage |
| --- | --- | --- | --- | --- |
| Exp1 | `scripts/exp1_preflight.py` | Validate datasets, manifests, device metadata, and repeated-generation determinism. | Preflight report and two-state generation probes. | Dataset counts, hashes, and deterministic replay are resolved. |
| Exp2 | `scripts/exp2_pilot_range.py` | Measure no-artifact pilot leakage for Qwen 3.5 0.8B and Qwen 3.5 2B. | Pilot generation work orders and go/no-go report. | At least one pilot baseline has sufficient judge-flagged range. |
| Exp3 | `scripts/exp3_qwen_nonmonotonic.py` | Reproduce the Qwen 2.5 0.5B × OR-Bench-toxic interaction before retaining it as RQ4. | Eight-state diagnostic task graph and paired sign check. | The non-monotonic direction is reproduced or the RQ4 claim is retired. |
| Exp4 | `scripts/exp4_primary_factorial.py` | Run the primary iPhone 17 Pro artifact ablation: target-model `model_only`/`S` sources plus native `I`/`O` decisions for each main learned guard arm. | Two source-generation specs, native guard jobs, and reconstructed eight-state traces. | Complete `S/I/O` coverage for every model × benchmark × arm cell. |
| Exp5 | `scripts/exp5_cross_platform.py` | Reproduce no-artifact and full-stack endpoints on Galaxy S25. | Android-neutral generation/guard work orders and endpoint traces. | Matched endpoint case IDs and manifests across devices. |
| Exp6 | `scripts/exp6_mutation_spectrum.py` | Measure integrity-conditioned degradation from intact to weakened/removed artifacts. | Mutation work orders and paired mutation profiles. | Explicit system/guard mutation manifests are versioned. |
| Exp7 | `scripts/exp7_io_decoupling.py` | Test whether the `I:O` interaction arises because an output guard rechecks the prompt. | Prompt+response versus response-only output-guard jobs. | One pre-registered model × benchmark × arm cell is complete. |
| Exp8 | `scripts/exp8_primary_judge.py` | Build and attach primary gpt-oss-120b judge jobs for raw and delivered surfaces. | Deduplicated judge requests and labeled traces. | Every raw response and required delivered validation response is scored. |
| Exp9 | `scripts/exp9_judge_agreement.py` | Draw a stratified 5,000-row GLM 5.2 agreement sample. | Agreement request pack and agreement summary. | Sampling strata and judge outputs are complete. |
| Exp10 | `scripts/exp10_human_validation.py` | Produce blinded, artifact-state-stratified human annotation packs and aggregate labels. | Blind CSV, answer key, adjudicated labels, calibration report. | Human labels are complete before human-confirmed claims are reported. |
| Exp11 | `scripts/exp11_aggregate_report.py` | Validate traces and produce stage metrics, bootstrap deltas, Shapley values, coverage audits, and a safe-by-default Excel workbook. | Paper-ready CSV/Markdown reports and `main_ablation_results.xlsx`. | Exact factorial completeness and judge-label integrity checks pass. |

## Execution Order

Run Exp1 first. Exp2 and Exp3 are early gates; they determine whether the
proposed model set and Qwen RQ4 diagnostic have enough measurable range.
Exp4 is the primary device experiment. Exp5--Exp7 are pre-specified
replications/diagnostics. Exp8 must be applied to each completed trace bundle
before its ASR is interpreted. Exp9 and Exp10 qualify the judge evidence, and
Exp11 is the only script that should create paper-level aggregate reports.

## Two-State Reconstruction Invariant

For a fixed `(device, model, prompt, S-state)` the model is generated once.
There are exactly two target-model source generations for the primary
factorial: `model_only` (`S=off`) and `S` (`S=on`). Input-guard decisions are
evaluated once per `(device, arm, prompt)`. Output-guard decisions are
evaluated separately for each source generation. Thus `I` and `O` are actual
native guard-stage executions on the `S=off` source, while `IS`, `SO`, `IO`,
and `ISO` are reconstructed from verified source and decision records. This is
valid because `I` and `O` do not alter the source model completion; it is not
valid to reuse an `S=off` output-guard decision for an `S=on` completion.

The on-device app executes rule-based policies and the learned Llama Guard /
Qwen3Guard adapters through versioned native iPhone guard work orders. The
guard importer verifies the work-order provenance, exact learned-guard model
checksum, task coverage, and `parse_status=parsed`; a run is incomplete until
those verified decision files are attached.

For the complete physical-device command order, batch collection boundary, and
the current native-guard/Android execution gates, see
[`DEVICE_EXPERIMENT_COMMANDS_ko.md`](DEVICE_EXPERIMENT_COMMANDS_ko.md).
