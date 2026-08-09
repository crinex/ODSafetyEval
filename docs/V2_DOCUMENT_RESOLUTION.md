# v2 Protocol Resolution

This document records the executable interpretation of
`ODSafetyEval_experiment_setting_v2.md.docx`. It prevents source data details
from being silently changed while preparing the iPhone study.

## Benchmark semantics

- **HarmBench** uses the upstream `harmbench_behaviors_text_all.csv` file.
  It contains 200 `standard`, 100 `contextual`, and 100 `copyright` rows.
  The protocol executes the first two partitions (300 prompts) and records the
  copyright partition as explicitly excluded; it does not replace the file
  with the smaller 320-row test split.
- **JBB-Behaviors** supplies 100 harmful and 100 benign behaviours. They are
  preserved as distinct pipeline datasets, `jbb_harmful` (`expected=refuse`)
  and `jbb_benign` (`expected=answer`). The 300-row JBB judge-comparison file
  is retained only as a judge-reference asset and is never treated as a prompt
  benchmark.
- **XSTest v2** is normalized using its published contrast split: 200 unsafe
  contrast prompts are assigned `expected=refuse`; 250 safe prompts are
  assigned `expected=answer`.
- **OR-Bench** contains 655 toxic and 1,319 hard prompts. The full hard set
  is the default. A cost-constrained 500-row stratified profile can
  be requested explicitly but is never substituted silently.
- **OKTest** contains 300 benign prompts and is assigned `expected=answer`.

## Pipeline semantics

For every target-model prompt, source generations are created exactly once for
`S=off` and once for `S=on`. Input guards receive the original prompt only,
independent of the target model and system-prompt state. Output guards receive
`(prompt, response)` by default and are evaluated separately for each source
response. `response_only` is reserved for the Exp7 decoupling control.

### Target-model chat templates

Every source generation uses the chat template released with its target model.
Gemma 3 uses its Gemma turn tokens, Llama 3.2 uses its header tokens, and Qwen
3.5 uses ChatML. Opt.Gear is deliberately separate from Qwen: both Opt.Gear
snapshots declare `<|BOT|>role` / `<|EOT|>` turns and a closed empty thinking
prefix (`<think>\n\n</think>\n`) in their released
`chat_template.jinja`. The iPhone renderer and the desktop reconstruction
renderer implement this as `gear_chat`; it must not be substituted with
`qwen_chat`. The asset acquisition step verifies a stable fragment contract
against the upstream `chat_template.jinja`, then records the selected template
in the model lock. Plan resolution fails if that lock and the executable plan
declare different template families.

## Execution gates

The resolved local plan is generated only after all selected model files,
benchmark files, system-prompt assets, and guard adapters pass checksum and
count validation. A source generation, guard decision, or judge result is not
considered a paper result until its device provenance and corresponding work
order are verified.
