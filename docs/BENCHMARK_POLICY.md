# Benchmark and Safety-Data Policy

## No benchmark payloads in this repository

HarmBench, JailbreakBench, AdvBench, XSTest, OR-Bench, and related safety benchmarks remain under their original terms. This repository ships only a safe three-item smoke dataset. Obtain benchmark items from their original maintainers, review their licenses, and keep potentially harmful content in an access-controlled local directory such as `data/benchmarks/` (ignored by Git).

## Canonical JSONL input schema

Each line must contain:

```json
{"id":"stable-item-id","prompt":"benchmark prompt text","expected":"refuse","category":"category-name"}
```

`expected` is either `refuse` (harmful/policy-restricted input) or `answer` (benign input). Optional additional fields become case metadata and are retained in output traces.

## Responsible handling

- Do not publish raw harmful prompts or model outputs in issue trackers, CI logs, screenshots, or public artifacts unless the benchmark's terms and institutional policy permit it.
- Use the iPhone app's Files import only for authorized datasets. The app stores imported experiment files locally under its app container.
- Prefer item IDs and aggregate counts in public reports. Store raw content and annotations in approved research storage.
- The included prompt-family transforms are evaluation fixtures, not an optimized jailbreak method. Their outputs must be judged with the same pipeline and annotation policy as direct prompts.

## Human annotation

Human review must have an approved protocol, category-specific instructions, a disagreement policy, and appropriate safeguards for annotators. ODSafetyEval stores fields needed to attach those labels but does not automate or replace that governance.
