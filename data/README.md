# Data Layout

`samples/` contains only a safe deterministic smoke dataset.

`calibration/precision_stratified_160_20260726/` contains a fixed 160-row, blinded
human-annotation pack used to calibrate the reported judge signal. It includes
benchmark-derived prompts and delivered responses, so it is a limited reproducibility
artifact rather than a replacement for the original benchmark datasets. Annotators
should receive only `blind_annotations.csv`; retain `answer_key.csv` separately until
annotation is complete. This calibration pack is excluded from the anonymous
supplementary archive.

Put authorized public benchmark files under `data/benchmarks/` locally. That directory is ignored by Git to avoid redistributing safety-sensitive benchmark prompts. Follow `docs/BENCHMARK_POLICY.md` for the required JSONL format.
