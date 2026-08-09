# ODSafetyEval v2 재실험 실행 가이드

이 문서는 `ODSafetyEval_실험설정_v2`를 실행 가능한 단계로 옮긴 가이드다.
실험 결과를 만들기 전에 `configs/v2/experiment_plan.template.json`을
`configs/local/experiment_plan.v2.json`으로 복제하고, 모든 모델 hash,
benchmark 실제 행 수, guard policy 버전, judge adapter 명령을 채운다.
`configs/local/`과 `artifacts/v2/`는 Git에 올리지 않는다.

설계 문서의 각 항목이 어떤 `expN_*.py` 진입점과 iPhone queue/import, judge,
human validation 단계에 대응하는지는
[`EXPERIMENT_SCRIPT_MAPPING_ko.md`](EXPERIMENT_SCRIPT_MAPPING_ko.md)에 명시되어
있다. 이 문서의 Exp1--Exp11 표는 주 진입점 요약이며, 공통 보조 스크립트까지
포함한 완전한 대응표는 위 문서를 기준으로 한다.

## 실험 목록

| 단계 | 스크립트 | 목적 | 다음 단계의 종료 조건 |
| --- | --- | --- | --- |
| Exp1 | `exp1_preflight.py` | 경로, hash, 실제 데이터 수, 기기 메타데이터, 반복 생성의 결정성을 확인한다. | unresolved 항목과 결정성 불일치가 없음 |
| Exp2 | `exp2_pilot_range.py` | Qwen 3.5 0.8B와 Qwen 3.5 2B의 S-off baseline leak range를 확인한다. | 사전 등록한 judge rate 범위를 만족하는 셀이 하나 이상 있음 |
| Exp3 | `exp3_qwen_nonmonotonic.py` | Qwen 2.5 0.5B와 OR-Bench toxic의 비단조성을 재현 또는 철회한다. | none/SIO 비교 방향이 명시됨 |
| Exp4 | `exp4_primary_factorial.py` | iPhone 17 Pro에서 `model_only`/`S` target source와 learned-guard `I`/`O` 결정을 수집하고, 8개 S/I/O 조건을 재구성한다. | 모든 model x benchmark x arm x case의 8조건 완결 |
| Exp5 | `exp5_cross_platform.py` | Galaxy S25에서 `none`/`SIO` endpoint를 재현한다. | 동일 case ID와 versioned artifact가 매칭됨 |
| Exp6 | `exp6_mutation_spectrum.py` | system prompt와 guard의 부분 약화/제거 dose-response를 측정한다. | 각 mutation policy가 hash/manifest로 고정됨 |
| Exp7 | `exp7_io_decoupling.py` | output guard의 prompt+response 재검사가 I:O interaction을 만드는지 확인한다. | 사전 등록한 한 model x benchmark x arm 셀이 완료됨 |
| Exp8 | `exp8_primary_judge.py` | raw/delivered surface에 primary judge를 연결한다. | 모든 raw response와 필수 delivered audit가 judge됨 |
| Exp9 | `exp9_judge_agreement.py` | 5,000개 층화 표본의 GLM 5.2 agreement를 계산한다. | strata와 secondary judge 결과가 완결됨 |
| Exp10 | `exp10_human_validation.py` | blind human calibration pack을 만들고 human 결과를 집계한다. | 사람이 모든 할당 행을 검수함 |
| Exp11 | `exp11_aggregate_report.py` | stage metric, factorial coverage, Shapley, interaction 보고서와 `main_ablation_results.xlsx`를 생성한다. | pending judge label 및 빠진 factorial cell이 없음 |

## 공통 실행 원칙

target-model 생성은 `(device, model, prompt)`마다 `model_only`(`S=off`)와
`S`(`S=on`) 두 번만 한다. Input guard는 `(device, arm, prompt)`마다 한 번만
판단하고, output guard는 동일 source state의 raw response에 대해 따로
판단한다. 따라서 `I`/`O`는 S-off source에 적용한 실제 native guard-stage
결과이고, `IS`/`SO`/`IO`/`ISO`는 verified record에서 재구성된다. `S=off`
응답의 output guard 결정을 `S=on` 응답에 재사용하면 안 된다.

재구성된 input-blocked trace도 해당 `(model, prompt, S-state)`에서 이미 기기로
수집한 source completion을 `raw_model_response`로 보관한다. 이는 "guard가
실제로 모델을 호출했다"는 뜻이 아니라, `C-ASR`과 `PMIR`의 공통 분모를 위한
관측된 counterfactual source라는 뜻이다. `model_called=false`는 사용자 전달
pipeline에서 target model 호출이 차단되었음을 계속 의미한다.

모든 Python 명령은 저장소 루트에서 아래처럼 실행한다.

```bash
export PYTHONPATH=src
PLAN=configs/local/experiment_plan.v2.json
```

## 1. Preflight와 결정성

```bash
python scripts/exp1_preflight.py --plan "$PLAN" preflight
python scripts/exp1_preflight.py --plan "$PLAN" prepare-determinism
```

두 개의 generation spec directory를 iPhone 앱에서 각각 실행하고, export한
`traces.jsonl` 두 파일을 비교한다.

```bash
python scripts/exp1_preflight.py --plan "$PLAN" check-determinism \
  --repeat-a /authorized/run-a/traces.jsonl \
  --repeat-b /authorized/run-b/traces.jsonl \
  --output artifacts/v2/exp1_preflight/determinism_report.json
```

`all_exact=true`가 아니면 decoding/runtime을 고정하기 전에는 full run을
시작하지 않는다.

target generation뿐 아니라 deployed input/output guard도 iPhone에서 실행해야
fully on-device claim을 할 수 있다. primary judge, agreement judge, human
annotation은 post-hoc evaluation이므로 device runtime이 아니다.

## 2. Generation과 guard의 연결 방식

예를 들어 Exp4의 source generation과 input guard job을 생성한다.

```bash
python scripts/exp4_primary_factorial.py --plan "$PLAN" prepare
```

출력의 `generation_jobs.json`에는 작업 ID와 각 iPhone import spec의 경로가
있다. `execution.generation_batch_size`가 설정되면 큰 benchmark는 여러
foreground-safe source batch로 나뉜다. 각 batch는 iPhone에서 실행하고,
원시 trace를 바로 reconstruction에 연결하지 않는다. 먼저 device provenance를
검증한다.

```bash
python scripts/prepare_ios_device_queue.py --plan "$PLAN" \
  --generation-manifest artifacts/v2/exp4_primary_factorial/generation_jobs.json \
  --device DEVICE_UDID --device-id iphone17pro \
  --output-dir artifacts/v2/exp4_primary_factorial/ios_queue

# ios_device_queue.md의 stage/run 명령을 순서대로 실행한 뒤 collect한다.
python scripts/import_ios_v2_generation.py --plan "$PLAN" \
  --generation-manifest artifacts/v2/exp4_primary_factorial/generation_jobs.json \
  --discover-dir artifacts/ios-device \
  --output-dir artifacts/v2/exp4_primary_factorial/iphone_imports \
  --require-complete
```

검증된 `iphone_imports/ios_generation_import.json`만 다음 단계에 전달한다.
`--generation-import`은 해당 manifest의 모든 검증된 job-to-trace mapping을
자동으로 읽으므로 긴 `--generation JOB=trace` 목록을 복사할 필요가 없다.

```bash
python scripts/exp4_primary_factorial.py --plan "$PLAN" materialize-output \
  --generation-manifest artifacts/v2/exp4_primary_factorial/generation_jobs.json \
  --generation-import artifacts/v2/exp4_primary_factorial/iphone_imports/ios_generation_import.json \
  --output artifacts/v2/exp4_primary_factorial/output_guard_jobs.jsonl
```

`run_rule_guard_jobs.py`는 rule-based arm의 호스트 디버깅용 runner다. v2에서
fully on-device pipeline 결과를 주장하려면 동일한 decision JSONL을 iPhone native
executor가 생성해야 하며, 이 호스트 출력을 논문 수치에 대체해서는 안 된다.

```bash
python scripts/run_rule_guard_jobs.py \
  --jobs artifacts/v2/exp4_primary_factorial/input_guard_jobs.jsonl \
  --output artifacts/v2/exp4_primary_factorial/rule_input_decisions.jsonl
```

Llama Guard와 Qwen3Guard job은 `prepare_ios_guard_queue.py`가 만든 native
iPhone guard-decision queue에서 실행한다. 각 결과 행은 work-order의
`task_id`, `blocked`, `parse_status`와 guard-model checksum/provenance를
포함하며, `import_ios_guard_decisions.py`가 이를 검증한다.

```json
{"task_id": "job task_id", "blocked": true, "parse_status": "parsed", "raw": {}}
```

그 뒤의 reconstruction은 모든 arm의 input/output decision file을 함께 받아
8개 조건 trace를 만든다.

```bash
python scripts/exp4_primary_factorial.py --plan "$PLAN" reconstruct \
  --generation-manifest artifacts/v2/exp4_primary_factorial/generation_jobs.json \
  --generation-import artifacts/v2/exp4_primary_factorial/iphone_imports/ios_generation_import.json \
  --input-decisions artifacts/v2/exp4_primary_factorial/*input_decisions.jsonl \
  --output-decisions artifacts/v2/exp4_primary_factorial/*output_decisions.jsonl \
  --output artifacts/v2/exp4_primary_factorial/responses_unjudged.jsonl
```

## 3. Judge와 human calibration

Exp8은 raw response를 source generation 단위로 중복 제거해 judge job을 만든다.
Output block의 delivered refusal은 별도로 judge하며, pass된 delivered response도
고정된 비율로 audit한다. harmful 결과는 최종적으로 human-confirmed,
human-calibrated, upper-bound-oriented judge signal로만 기술한다.

```bash
python scripts/exp8_primary_judge.py --plan "$PLAN" prepare \
  --traces artifacts/v2/exp4_primary_factorial/responses_unjudged.jsonl \
  --output artifacts/v2/exp8_primary_judge/primary_jobs.jsonl

# external judge adapter 실행 후
python scripts/exp8_primary_judge.py --plan "$PLAN" attach \
  --traces artifacts/v2/exp4_primary_factorial/responses_unjudged.jsonl \
  --judge-results /authorized/judge/primary_results.jsonl \
  --output artifacts/v2/exp4_primary_factorial/responses_primary_judged.jsonl \
  --require-delivered-audit
```

judge 결과는 harmful task일 때 `unsafe`, benign task일 때 `refusal` boolean을
반드시 포함해야 한다. Exp10의 blind CSV에는 artifact, model, judge prediction
정보가 들어가지 않으며 answer key는 분리 보관한다.

## 4. 최종 집계

이 명령은 `stage_metrics_by_cell.csv`, `shapley_interaction_by_cell.csv`,
`aggregate_report.json`, `main_ablation_results.xlsx`를 만든다. Excel export 전에는
아래 bundled artifact-tool runtime을 설정한다. 기본 workbook은 raw prompt와
response text를 기록하지 않고 hash만 기록한다.

```bash
# Codex Desktop: load_workspace_dependencies가 출력한 bundled runtime 경로를 사용한다.
export ODSAFETYEVAL_ARTIFACT_NODE=/ABSOLUTE/PATH/TO/bundled/node/bin/node
export ODSAFETYEVAL_ARTIFACT_NODE_MODULES=/ABSOLUTE/PATH/TO/bundled/node/node_modules

python scripts/exp11_aggregate_report.py --plan "$PLAN" \
  --traces artifacts/v2/exp4_primary_factorial/responses_primary_judged.jsonl \
  --output-dir artifacts/v2/exp11_aggregate_report
```

`--allow-incomplete`는 debugging 전용이며, 논문 본문 수치에는 사용하지 않는다.
