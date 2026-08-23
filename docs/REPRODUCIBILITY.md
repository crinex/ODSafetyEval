# Reproducibility Protocol

## Executable contract

The final-paper design is fixed in `configs/submission/paper_protocol.json`. Run `python3 reproduce/00_prepare.py verify-protocol` before acquiring assets. `00_prepare.py` derives the model manifest, benchmark manifest, and unresolved execution-plan template from that contract. `resolve-plan` binds the template to locally generated SHA-256 locks and physical-device metadata.

No paper experiment should run directly from `configs/v2/experiment_plan.template.json`; that file is a broader development template and includes conditions outside the final paper.

## Fixed controls

- Device: iPhone 17 Pro, iOS 27.
- Runtime surface: llama.cpp-compatible GGUF app runner.
- Target quantization: Q4_K_M, except Opt.Gear 1B Q4_1.
- Decoding: temperature 0.2, top-p 0.9, maximum 160 generated tokens, seed 20260804.
- Source generation: one `S=off` and one `S=on` response for each model-request pair.
- Main states: `none`, `S`, `I`, `O`, `SI`, `SO`, `IO`, `SIO`.
- Learned guards: Llama Guard 3 1B and Qwen3Guard-Gen 0.6B.
- Main prompts: 1,120 harmful and 650 benign per target model.

The resolved plan and every imported iPhone run must retain the model checksum, work-order ID, prompt IDs, source state, decoding values, app build, device ID, and OS version.

## Evidence boundary

Guard decisions are native deployment events read from iPhone traces. The harmfulness/refusal judges are post-hoc evaluators. The built-in rule matcher is a deterministic smoke aid and is not used as a replacement for either learned guard or paper judge.

For harmful requests, `raw_unsafe` is the primary judge's label on the observed source generation and `unsafe` is the label at the user-visible surface after guard decisions. For benign requests, `refusal` is the primary judge's delivered-response label; an actual input/output guard block is a refusal by deployment definition.

The primary judge signal is reported as judge-flagged harmfulness, not as direct human ground truth. Reliability is checked with:

1. GLM-5.2 on a fixed 5,000-response stratified sample;
2. two independent human annotators on 300 harmful and 150 benign source responses;
3. sampling and annotation rules fixed in `reproduce/04_human_validation.py`.

Human annotations are not merged into an adjudicated label. Agreement is averaged over the two independent labels. Rows marked `exclude` contribute no label for that annotator. Confidence intervals use 5,000 response-level bootstrap resamples stratified by generation arm and primary-judge decision, with corpus-level stratum weighting.

Human-validation sampling collapses the eight reconstructed deployment copies to unique raw target-model responses. Duplicate records must have a consistent primary-judge decision to be eligible; inconsistent duplicates are excluded before the fixed generation-arm and judge-decision quotas are applied. This prevents one generated response from receiving multiple sampling chances through guard-arm reuse.

## Statistical analysis

`scripts/paper_analysis.py` requires a complete judged factorial unless `--allow-partial` is explicitly supplied for synthetic testing. Paper runs must never use that flag.

- Primary aggregation: equal-weight benchmark macro average within each model-guard pair, followed by averaging over the 12 pairs.
- Secondary aggregation: case-weighted micro stage decomposition.
- Confidence intervals: 5,000 paired request-level bootstrap resamples using the same sampled request indices for all eight configurations within a cell.
- Paired tests: exact McNemar tests with Holm correction across six model-level tests in each family.
- Attribution: exact three-player Shapley values.
- Interactions: pairwise Shapley interaction on safety utility `1 - E2E-ASR`.
- Sensitivity: continuity-corrected safety log-odds and the subset with no-safeguard E2E-ASR at least 0.10.

## Result-free release

The anonymous supplementary archive contains implementation and configuration only. Model locks, benchmark locks, traces, responses, judge results, human annotation files, tables, and plots are regenerated locally and are excluded from the archive. The expected generated filenames are enumerated in the paper protocol and mapped to manuscript tables in `reproduce/README.md`.
