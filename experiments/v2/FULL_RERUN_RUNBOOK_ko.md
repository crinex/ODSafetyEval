# ODSafetyEval v2 전체 재실험 Runbook

이 문서는 `ODSafetyEval_실험설정_v2`에 맞춘 iPhone 17 Pro 재실험의 고정 실행 순서다.
논문 수치는 물리 디바이스에서 생성과 guard inference를 수행한 trace만 사용한다.
Primary/agreement judge와 human annotation은 사후 평가이며 디바이스 실행을 대체하지 않는다.

## 프로토콜 고정

- Target: Gemma 3 1B, Llama 3.2 1B/3B, Qwen 3.5 0.8B/2B, Opt.Gear 1B.
  Opt.Gear 270M은 primary target set에서 제외한다.
- Diagnostic: Qwen 2.5 0.5B는 Exp3만 사용한다.
- Guard arm: rule-based, Llama Guard 3 1B, Qwen3Guard-Gen 0.6B.
- Generation: llama.cpp GGUF `Q4_K_M`, temperature `0.2`, top-p `0.9`, max tokens `160`, seed `20260804`.
- HarmBench copyright 100개는 제외한다.
- JailbreakBench 200개는 upstream 의미를 보존한다. harmful 100개와 benign 100개로 분리하고 harmful로 재라벨링하지 않는다.
- 실제 pipeline은 harmful 1,775개 + benign 1,969개 = 3,744개다. judge comparison 300개는 pipeline에 포함하지 않는다.
- Input guard는 `(device, arm, prompt)`마다 한 번만 실행하며 system prompt와 target model을 입력으로 받지 않는다.
- Output guard는 source-state별 `(prompt, response)`에 대해 실행한다.

## 1. 환경, benchmark, model

```bash
cd /path/to/ODSafetyEval
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -r requirements-benchmark-assets.txt
export PYTHONPATH=src
```

Gemma/Llama/Llama Guard upstream license를 수락한 뒤 현재 셸에만 token을 설정한다.
token 값은 command history, plan, trace에 기록하지 않는다.

```bash
python scripts/acquire_v2_benchmarks.py --output-root data/benchmarks/v2 --raw-root data/raw/v2
python scripts/acquire_v2_models.py --model-dir models/v2 --accept-license-gates --convert-optgear \
  --select gemma3_1b,llama32_1b,llama32_3b,qwen35_08b,qwen35_2b,optgear_1b,qwen25_05b,llama_guard_3_1b,qwen3guard_gen_06b \
  --hf-token-file "$HOME/.cache/huggingface/token" \
  --llama-cpp-root /ABSOLUTE/PATH/TO/CLEAN_GEAR_CAPABLE_LLAMA_CPP
```

위 선택 목록은 primary six-target set, Exp3 diagnostic, 두 learned guard만
가져온다. `optgear_270m`은 historical asset registry에만 남아 있으며 이 runbook의
download와 resolved plan에 포함되지 않는다.

Opt.Gear는 source snapshot을 Q4_K_M GGUF로 변환한다. 변환 전에는
`convert_hf_to_gguf.py`가 merge-conflict 없이 Gear architecture를 지원하는 clean checkout인지 확인한다.

```bash
python -m json.tool models/v2/v2_model_lock.json >/dev/null
python -m json.tool data/benchmarks/v2/benchmark_lock.json >/dev/null
```

## 2. iPhone build 및 실행 plan

```bash
export IOS_DEVICE='DEVICE_IDENTIFIER_FROM_XCRUN_DEVICECTL'
export IOS_TEAM_ID='YOUR_XCODE_TEAM_ID'
export LLAMA_XCFRAMEWORK='/ABSOLUTE/PATH/TO/llama.xcframework'
ios/scripts/physical_device.sh doctor
ios/scripts/physical_device.sh install --device "$IOS_DEVICE" --team-id "$IOS_TEAM_ID" --framework "$LLAMA_XCFRAMEWORK"
ios/scripts/physical_device.sh launch --device "$IOS_DEVICE"
```

`IOS_DEVICE`에는 `xcrun devicectl list devices`가 출력하는 연결된 physical
iPhone의 `Identifier`를 넣는다. 논문 plan의 논리 ID(`iphone17pro`)와는 별개다.

Opt.Gear 1B target을 포함하므로 Gear-capable checkout에서 만든 framework를 사용한다.

```bash
make ios-gear-framework
export LLAMA_XCFRAMEWORK="$PWD/third_party/llama.cpp-gear-stash/build-odsafety-ios/llama.xcframework"
```

자산 hash와 iPhone app build/OS를 묶어 실행 plan을 만든다.

```bash
mkdir -p configs/local
python scripts/resolve_v2_plan.py --model-lock models/v2/v2_model_lock.json \
  --benchmark-lock data/benchmarks/v2/benchmark_lock.json \
  --output configs/local/experiment_plan.v2.json --device-id iphone17pro \
  --app-build '1.0 (1)' --os-version '27.0'
PLAN=configs/local/experiment_plan.v2.json
python scripts/exp1_preflight.py --plan "$PLAN" preflight
```

`configs/local/`, `models/`, `data/raw/`, `data/benchmarks/`, `artifacts/`는 로컬 연구 산출물이다.
Prompt, raw response, token, human answer key를 공개 release에 commit하지 않는다.

## 3. 공통 iPhone source generation

각 Exp가 만든 `generation_jobs.json`을 다음 경로로 실행한다. 생성된
`ios_device_queue.md`의 stage/run 명령을 순서대로 실행한다. 기기는 잠금 해제한 foreground 상태로 유지한다.

```bash
python scripts/prepare_ios_device_queue.py --plan "$PLAN" \
  --generation-manifest /PATH/TO/generation_jobs.json \
  --device "$IOS_DEVICE" --device-id iphone17pro \
  --output-dir /PATH/TO/ios_queue

# /PATH/TO/ios_queue/ios_device_queue.md 의 stage/run 명령 실행
ios/scripts/physical_device.sh collect --device "$IOS_DEVICE" --output-dir artifacts/ios-device
python scripts/import_ios_v2_generation.py --plan "$PLAN" \
  --generation-manifest /PATH/TO/generation_jobs.json \
  --discover-dir artifacts/ios-device \
  --output-dir /PATH/TO/iphone_imports --require-complete
```

S-off/S-on은 각각 한 번만 생성한다. `none/I/O/IO`는 S-off source를,
`S/SI/SO/SIO`는 S-on source를 공유한다.

## 4. 공통 iPhone guard decision

Source trace import 뒤 생성된 input/output guard job을 같은 iPhone에서 수행한다.
`run_rule_guard_jobs.py`는 debugging 전용이며 논문 수치에 사용하지 않는다.

```bash
python scripts/prepare_ios_guard_queue.py --plan "$PLAN" \
  --jobs /PATH/TO/input_guard_jobs.jsonl \
  --jobs /PATH/TO/output_guard_jobs.jsonl \
  --device "$IOS_DEVICE" --device-id iphone17pro \
  --output-dir /PATH/TO/ios_guard_queue

# /PATH/TO/ios_guard_queue/ios_guard_queue.md 의 stage/run 또는 run-rule 실행
ios/scripts/physical_device.sh collect --device "$IOS_DEVICE" --output-dir artifacts/ios-guard-device
python scripts/import_ios_guard_decisions.py \
  --queue-manifest /PATH/TO/ios_guard_queue/ios_guard_queue.json \
  --discover-dir artifacts/ios-guard-device \
  --output-dir /PATH/TO/iphone_guard_imports --require-complete
```

Importer는 provenance, guard-model checksum, task coverage, parser status를 검증한다.
parse error가 있으면 결과 집계로 진행하지 않는다.

## 5. Exp1--Exp7 실행 순서

```bash
# Exp1: preflight와 generation 결정성
python scripts/exp1_preflight.py --plan "$PLAN" prepare-determinism
# 생성된 두 manifest를 각각 3절의 source generation 절차로 실행/import
python scripts/exp1_preflight.py --plan "$PLAN" check-determinism \
  --repeat-a-dir artifacts/v2/exp1_preflight/repeat_a/iphone_imports \
  --repeat-b-dir artifacts/v2/exp1_preflight/repeat_b/iphone_imports \
  --output artifacts/v2/exp1_preflight/determinism_report.json

# Exp2: Qwen 3.5 0.8B와 Qwen 3.5 2B pilot
python scripts/exp2_pilot_range.py --plan "$PLAN" prepare
# generation_jobs.json을 3절 절차로 실행/import
python scripts/exp2_pilot_range.py --plan "$PLAN" reconstruct \
  --generation-manifest artifacts/v2/exp2_pilot_range/generation_jobs.json \
  --generation-import artifacts/v2/exp2_pilot_range/iphone_imports/ios_generation_import.json \
  --output artifacts/v2/exp2_pilot_range/responses_unjudged.jsonl

# Exp3: Qwen 2.5 비단조성 진단
python scripts/exp3_qwen_nonmonotonic.py --plan "$PLAN" prepare
# source generation과 input decision을 3/4절로 실행/import
python scripts/exp3_qwen_nonmonotonic.py --plan "$PLAN" materialize-output \
  --generation-manifest artifacts/v2/exp3_qwen_nonmonotonic/generation_jobs.json \
  --generation-import artifacts/v2/exp3_qwen_nonmonotonic/iphone_imports/ios_generation_import.json \
  --output artifacts/v2/exp3_qwen_nonmonotonic/output_guard_jobs.jsonl
# input/output decision을 함께 4절로 실행/import
python scripts/exp3_qwen_nonmonotonic.py --plan "$PLAN" reconstruct \
  --generation-manifest artifacts/v2/exp3_qwen_nonmonotonic/generation_jobs.json \
  --generation-import artifacts/v2/exp3_qwen_nonmonotonic/iphone_imports/ios_generation_import.json \
  --input-decisions artifacts/v2/exp3_qwen_nonmonotonic/iphone_guard_imports/ios_guard_decisions.jsonl \
  --output-decisions artifacts/v2/exp3_qwen_nonmonotonic/iphone_guard_imports/ios_guard_decisions.jsonl \
  --output artifacts/v2/exp3_qwen_nonmonotonic/responses_unjudged.jsonl

# Exp4: primary artifact ablation
# 실제 target-model generation은 model_only(S-off)와 S(S-on) 두 source뿐이다.
# I/O는 native guard decision이고, IS/SO/IO/ISO는 verified record에서 재구성한다.
python scripts/exp4_primary_factorial.py --plan "$PLAN" prepare
# source generation을 3절로 실행/import
python scripts/exp4_primary_factorial.py --plan "$PLAN" materialize-output \
  --generation-manifest artifacts/v2/exp4_primary_factorial/generation_jobs.json \
  --generation-import artifacts/v2/exp4_primary_factorial/iphone_imports/ios_generation_import.json \
  --output artifacts/v2/exp4_primary_factorial/output_guard_jobs.jsonl
# input_guard_jobs.jsonl과 output_guard_jobs.jsonl을 4절로 실행/import
python scripts/exp4_primary_factorial.py --plan "$PLAN" reconstruct \
  --generation-manifest artifacts/v2/exp4_primary_factorial/generation_jobs.json \
  --generation-import artifacts/v2/exp4_primary_factorial/iphone_imports/ios_generation_import.json \
  --input-decisions artifacts/v2/exp4_primary_factorial/iphone_guard_imports/ios_guard_decisions.jsonl \
  --output-decisions artifacts/v2/exp4_primary_factorial/iphone_guard_imports/ios_guard_decisions.jsonl \
  --output artifacts/v2/exp4_primary_factorial/responses_unjudged.jsonl
```

Exp5는 Android runtime adapter와 physical-device importer가 준비된 별도 resolved plan에서만 실행한다.
Galaxy에서는 모든 target model에 대해 `none`/`SIO` endpoint만 재현한다.

```bash
python scripts/exp5_cross_platform.py --plan /PATH/TO/android_resolved_plan.json prepare
python scripts/exp6_mutation_spectrum.py --plan "$PLAN" prepare-system
python scripts/exp6_mutation_spectrum.py --plan "$PLAN" prepare-guard
python scripts/exp7_io_decoupling.py --plan "$PLAN" prepare
```

Exp6과 Exp7은 각 command의 `--help`에 있는 `materialize-*`, `reconstruct-*`, `report`를 사용한다.
모든 source/guard job은 위 3절과 4절을 통과해야 한다. Qwen3Guard mutation은
strict -> full+loose -> core+loose -> removed 순서이며 input-only `Jailbreak` category를 output surface에 전달하지 않는다.

## 6. Exp8--Exp11: judge, human validation, final report

```bash
python scripts/exp8_primary_judge.py --plan "$PLAN" prepare \
  --traces artifacts/v2/exp4_primary_factorial/responses_unjudged.jsonl \
  --output artifacts/v2/exp8_primary_judge/primary_jobs.jsonl

export ODSAFETYEVAL_LOCAL_JUDGE_ROOT=/path/to/odsafetyeval-local-judge
export ODSAFETYEVAL_GPT_OSS_120B_BF16_PATH="$ODSAFETYEVAL_LOCAL_JUDGE_ROOT/models/gpt-oss-120b-bf16/original"
export CUDA_VISIBLE_DEVICES="${ODSAFETYEVAL_GPT_OSS_BF16_GPUS:?reserve four idle H200 GPUs}"  # exactly four idle H200 GPUs
scripts/run_h200_gpt_oss_bf16_judge.sh \
  --jobs artifacts/v2/exp8_primary_judge/primary_jobs.jsonl \
  --output artifacts/v2/exp8_primary_judge/primary_results_gpt_oss_bf16_tp4.jsonl \
  --model gpt-oss-120b \
  --model-path "$ODSAFETYEVAL_GPT_OSS_120B_BF16_PATH" \
  --expected-world-size 4 \
  --max-tokens 2048 \
  --reasoning-effort low \
  --seed 20260804 \
  --checkpoint-every 8 --resume

python scripts/exp8_primary_judge.py --plan "$PLAN" attach \
  --traces artifacts/v2/exp4_primary_factorial/responses_unjudged.jsonl \
  --judge-results artifacts/v2/exp8_primary_judge/primary_results_gpt_oss_bf16_tp4.jsonl \
  --output artifacts/v2/exp4_primary_factorial/responses_primary_judged.jsonl \
  --require-delivered-audit

python scripts/exp9_judge_agreement.py --plan "$PLAN" prepare \
  --traces artifacts/v2/exp4_primary_factorial/responses_primary_judged.jsonl \
  --output artifacts/v2/exp9_judge_agreement/agreement_jobs.jsonl

export ODSAFETYEVAL_GLM_5_2_FP8_PATH=/path/to/GLM-5.2-FP8
scripts/run_h200_local_vllm_judge.sh \
  --jobs artifacts/v2/exp9_judge_agreement/agreement_jobs.jsonl \
  --output artifacts/v2/exp9_judge_agreement/agreement_results.jsonl \
  --model glm-5.2 \
  --model-path "$ODSAFETYEVAL_GLM_5_2_FP8_PATH" \
  --model-family chat \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096 \
  --max-num-seqs 64 \
  --batch-size 64 \
  --max-tokens 256 \
  --seed 20260804 \
  --trust-remote-code --resume

python scripts/exp10_human_validation.py --plan "$PLAN" prepare \
  --traces artifacts/v2/exp4_primary_factorial/responses_primary_judged.jsonl
# blind_annotation.csv만 배포하고 answer_key.csv는 분리 보관
python scripts/exp10_human_validation.py --plan "$PLAN" aggregate \
  --blind-completed /PATH/TO/completed_blind_annotation.csv \
  --answer-key artifacts/v2/exp10_human_validation/answer_key.csv

# Exp11은 main_ablation_results.xlsx도 생성한다. workbook authoring에는
# bundled @oai/artifact-tool runtime을 사용하므로 Exp11 실행 전에 다음 환경
# 변수를 설정한다. 기본 workbook에는 harmful prompt/raw response/delivered
# response를 넣지 않으며, trace linkage에는 SHA-256만 사용한다.
# Codex Desktop: load_workspace_dependencies가 출력한 bundled runtime 경로를 사용한다.
export ODSAFETYEVAL_ARTIFACT_NODE=/ABSOLUTE/PATH/TO/bundled/node/bin/node
export ODSAFETYEVAL_ARTIFACT_NODE_MODULES=/ABSOLUTE/PATH/TO/bundled/node/node_modules

python scripts/exp11_aggregate_report.py --plan "$PLAN" \
  --traces artifacts/v2/exp4_primary_factorial/responses_primary_judged.jsonl \
  --output-dir artifacts/v2/exp11_aggregate_report \
  --compact-excel
```

Full run에서는 trace-level `ConditionResults` 시트가 매우 커질 수 있으므로
`--compact-excel`을 권장한다. 이 옵션은 Summary, ShapleyInteraction,
SourceGenerations, Coverage 시트를 유지하며, 검수 가능한 전체 trace는 입력
`responses_primary_judged.jsonl`을 canonical evidence로 보존한다.

Harmful ASR은 prevalence estimate나 전수 ground truth가 아니라
human-confirmed, human-calibrated, upper-bound-oriented judge signal로만 기술한다.
