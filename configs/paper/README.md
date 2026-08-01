# Paper-Compatible Configurations

The JSON files in this directory are executable templates. They deliberately omit model paths, benchmark payloads, and the final post-hoc judge implementation, because those are licensed, environment-specific, or governed research inputs.

## Required substitutions

1. Set `runner.binary` to a local `llama.cpp` executable and `runner.model` to an authorized GGUF file.
2. Point `datasets` to a locally obtained benchmark JSONL file.
3. Replace every `REPLACE_WITH_*` artifact string/list with a versioned manifest checked into your private experiment record.
4. Select the matching prompt template:

| Model family | `template` value |
| --- | --- |
| Gemma 3 IT | `gemma_chat` |
| Llama 3.2 IT | `llama3_chat` |
| Qwen 2.5 IT | `qwen_chat` |

5. Attach the same versioned post-hoc judge to raw and delivered response fields, then run the planned human-confirmation protocol.

## Templates

- `harmful_factorial.template.json`: eight `S/I/O` configurations for stage-wise harmful-request evaluation and Shapley attribution.
- `utility_factorial.template.json`: the same eight configurations on benign prompts for over-refusal analysis.
- `tampering_spectrum.template.json`: intact `SIO` plus named policy weakening/removal conditions.

Use `scripts/export_ios_experiment.py` to materialize any template with an authorized JSONL dataset for the iPhone app. The exporter preserves pipeline, mutation, generation, and case provenance in the resulting specification.
