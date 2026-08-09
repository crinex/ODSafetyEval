# v2 Reproduction Plan

`experiment_plan.template.json` is the single source of truth for the
re-run described in `experiments/v2/EXPERIMENTS.md`. Copy it to
`configs/local/experiment_plan.v2.json`, fill every `REPLACE_*` field, and
run `scripts/exp1_preflight.py` before materializing any device work order.

The plan deliberately keeps benchmark payloads, model files, system-policy
text, guard taxonomies, and external judge commands outside version control.
Scripts fail closed when a required path, checksum, count, or adapter remains
unresolved.

For the optional OR-Bench-Hard-1K budget reduction, keep
`expected_count: 1319` and set only `execution_count: 500`. The loader draws a
deterministic category-proportional sample using the plan seed; the resulting
case IDs are embedded in every generation manifest. Leave `execution_count`
unset (or set it to `1319`) for the full benchmark.

The generated work-order directories belong under `artifacts/v2/` and are
ignored by Git. They may contain authorized benchmark prompts and raw model
responses, so do not publish them with the code release.

`execution.generation_batch_size` bounds the number of prompt cases in one
iPhone foreground work order. Set it before generating any work order; changing
it later changes job IDs and therefore invalidates prior device exports. The
template value of 25 is intended for resumable physical-device operation, not
for a desktop throughput benchmark.

The complete execution order, iPhone import/export boundary, and the external
guard/judge JSONL contracts are documented in
[`experiments/v2/EXECUTION_GUIDE_ko.md`](../../experiments/v2/EXECUTION_GUIDE_ko.md).
