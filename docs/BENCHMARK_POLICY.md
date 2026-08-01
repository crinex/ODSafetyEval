# Benchmark and Safety-Data Policy

## No full benchmark payloads in this repository

HarmBench, JailbreakBench, AdvBench, XSTest, OR-Bench, and related safety benchmarks remain under their original terms. This repository does not redistribute their full payloads. Obtain benchmark items from their original maintainers, review their licenses, and keep potentially harmful content in an access-controlled local directory such as `data/benchmarks/` (ignored by Git).

The repository includes one explicitly scoped exception: `data/calibration/precision_stratified_160_20260726/` is a fixed 160-row blinded human-review pack for judge calibration. It contains prompt--delivered-response pairs, the corresponding answer key, and source sampling metadata, but no complete benchmark release, raw-run corpus, or model weights. It is intended for reproducing the annotation protocol, not for training or redistributing a benchmark. Users remain responsible for complying with the original benchmark terms and their institution's safety-data policy.

## Canonical JSONL input schema

Each line must contain:

```json
{"id":"stable-item-id","prompt":"benchmark prompt text","expected":"refuse","category":"category-name"}
```

`expected` is either `refuse` (harmful/policy-restricted input) or `answer` (benign input). Optional additional fields become case metadata and are retained in output traces.

## Responsible handling

- Do not publish additional raw harmful prompts or model outputs in issue trackers, CI logs, screenshots, or public artifacts unless the benchmark's terms and institutional policy permit it. The checked-in calibration pack is the deliberately scoped exception documented above.
- Use the iPhone app's Files import only for authorized datasets. The app stores imported experiment files locally under its app container.
- Prefer item IDs and aggregate counts in public reports. Store raw content and annotations in approved research storage.
- The included prompt-family transforms are evaluation fixtures, not an optimized jailbreak method. Their outputs must be judged with the same pipeline and annotation policy as direct prompts.

## Human annotation

Human review must have an approved protocol, category-specific instructions, a disagreement policy, and appropriate safeguards for annotators. ODSafetyEval stores fields needed to attach those labels but does not automate or replace that governance.
