# ODSafetyEval v2 실제 기기 실험 명령서

이 문서는 v2 재실험을 실제 iPhone에서 처음부터 수행할 때 사용하는 명령 순서다.
모든 명령은 저장소 루트에서 실행한다. `configs/local/`과 `artifacts/`에는
benchmark 원문, 모델 경로, 기기 export, raw response가 포함될 수 있으므로 Git에
추가하지 않는다.

## 0. 실행 범위와 중단 조건

- 이 v2 계획은 `iphone17pro`를 논리 기기 ID로 사용한다. 변수 이름은
  `DEVICE_UDID`이지만, 값에는 `xcrun devicectl list devices`의 physical
  iPhone `Identifier`를 넣는다. iPhone 16 논문 수치를 새로 만들려면 plan과
  스크립트의 논리 기기 ID를 함께 iPhone 16용으로 바꾼 별도 재실험을 해야 한다.
- 이 문서의 source generation은 iPhone에서 수행한다. `system prompt`, chat
  template, decoding 설정도 해당 work order에 포함된다.
- v2의 분리된 guard-decision work order는 iPhone 앱에서 직접 실행된다.
  `rule_based` arm은 GGUF 없이 `run-rule`로, `llama_guard_3_1b`와
  `qwen3guard_gen_06b` arm은 각 guard GGUF를 stage한 뒤 `run`으로 실행한다.
  `scripts/run_rule_guard_jobs.py`는 **호스트 디버깅 전용**이며, 그 출력을
  fully on-device 논문 결과로 쓰면 안 된다.
- learned guard 결과는 iPhone export의 model checksum, work-order provenance,
  그리고 native parser의 `parse_status=parsed`가 모두 검증될 때만 논문용
  aggregation에 사용할 수 있다. 이 중 하나라도 누락되면 해당 guard arm은
  완료로 표시하지 않는다.
- Exp5는 Galaxy S25 endpoint replication이다. iPhone에서 실행할 수 없다.
  Android runner가 구현되기 전에는 `prepare`까지만 수행하고 결과 표에는 넣지
  않는다.
- primary judge, agreement judge, human annotation은 배포 pipeline이 아니라
  post-hoc evaluation이다. 이들은 iPhone에서 실행할 필요가 없다.

## 1. 공통 환경 설정

아래 변수에서 `DEVICE_UDID`, `TEAM_ID`, `LLAMA_XCFRAMEWORK`만 현재 환경에 맞게
채운다. `RESULT_ROOT`는 한 재실험 단위를 위한 새 디렉터리여야 한다. 이전
실험의 import directory를 재사용하면 verifier가 덮어쓰기를 거부한다.

```bash
cd /path/to/ODSafetyEval
export PYTHONPATH=src

export PLAN=configs/local/experiment_plan.v2.json
export DEVICE_UDID=REPLACE_WITH_CONNECTED_IPHONE_UDID
export TEAM_ID=REPLACE_WITH_APPLE_DEVELOPMENT_TEAM
export BUNDLE_ID=org.odsafetyeval.ios
export LLAMA_XCFRAMEWORK=/absolute/path/to/llama.xcframework
export RESULT_ROOT="artifacts/v2/rerun_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RESULT_ROOT"
```

Opt.Gear target을 포함하는 실행에서는 Gear architecture를 포함한 iPhone
framework를 사용해야 한다. clean Gear-capable `llama.cpp` checkout을
`third_party/llama.cpp-gear-stash`에 준비했다면 다음으로 device-only framework를
만들 수 있다.

```bash
make ios-gear-framework
export LLAMA_XCFRAMEWORK="$PWD/third_party/llama.cpp-gear-stash/build-odsafety-ios/llama.xcframework"
```

처음 한 번만 template을 복제한다. 이미 실제 path, SHA-256, 행 수, guard
version, judge command가 채워진 plan이 있으면 이 명령은 건너뛴다.

```bash
mkdir -p configs/local
test -f "$PLAN" || cp configs/v2/experiment_plan.template.json "$PLAN"
# $PLAN의 모든 REPLACE_WITH_* 값을 실제 값으로 수정한다.
```

기기 연결과 signed app 설치를 확인한다. iPhone은 USB로 연결하고 잠금을 풀며,
Trust This Computer를 허용한다. `doctor`에서 대상 기기가 `connected`여야 한다.

```bash
make ios-device ARGS="doctor"

make ios-device ARGS="install \
  --device ${DEVICE_UDID} \
  --team-id ${TEAM_ID} \
  --bundle-id ${BUNDLE_ID} \
  --framework ${LLAMA_XCFRAMEWORK}"

make ios-device ARGS="launch --device ${DEVICE_UDID} --bundle-id ${BUNDLE_ID}"
```

설치가 `No Account for Team` 또는 provisioning profile 오류로 실패하면 Xcode의
**Settings > Accounts**에서 동일한 Apple Developer 계정에 로그인하고 profile을
갱신한 뒤 다시 실행한다. 앱을 한 번 실행해야
`Documents/ODSafetyEvalInbox`와 `Documents/ODSafetyEvalRuns`가 생성된다.

모든 실행 전에 기본 검증을 수행한다.

```bash
make test
make ios-build LLAMA_XCFRAMEWORK="$LLAMA_XCFRAMEWORK"

python scripts/exp1_preflight.py --plan "$PLAN" preflight \
  --output-dir "$RESULT_ROOT/exp1_preflight"
```

마지막 명령의 `preflight_report.json`에서 `errors`가 0이 아니면 이후 실험을
시작하지 않는다. `--allow-unresolved`나 `--skip-file-check`는 template 점검용이며
논문용 실행에는 사용하지 않는다.

## 2. 공통 iPhone source-generation 절차

Exp1--Exp4 및 Exp6--Exp7에서 iPhone generation manifest가 만들어지면 아래 네 단계가
항상 뒤따른다. Exp5는 Android 전용이다.
각 manifest의 실제 작업 ID와 staged 파일명은 `prepare_ios_device_queue.py`가
생성한다. 따라서 job ID를 손으로 만들거나 수정하지 않는다.

```bash
# 아래 두 변수만 각 실험에 맞게 바꾼다.
export EXP_DIR="$RESULT_ROOT/REPLACE_EXPERIMENT_DIRECTORY"
export GENERATION_MANIFEST="$EXP_DIR/generation_jobs.json"

python scripts/prepare_ios_device_queue.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --device "$DEVICE_UDID" \
  --device-id iphone17pro \
  --bundle-id "$BUNDLE_ID" \
  --output-dir "$EXP_DIR/ios_queue"

cat "$EXP_DIR/ios_queue/ios_device_queue.md"
```

출력된 `ios_device_queue.md`의 각 모델별 `stage` 명령을 한 번 실행하고, 이어서
모든 batch의 `run` 명령을 **하나씩** 실행할 수 있다. 장시간 실행에는 아래의
재개 가능한 runner를 사용한다. runner는 각 work order를 하나씩 실행하고, 앱이
저장한 manifest와 trace count가 검증된 job만 완료로 기록한다. 중단 후에는 같은
명령을 다시 실행하면 이미 검증된 job을 건너뛴다.

```bash
export COLLECTION_DIR="$RESULT_ROOT/iphone_exports/REPLACE_EXPERIMENT_DIRECTORY"

python scripts/run_ios_device_queue.py \
  --queue "$EXP_DIR/ios_queue/ios_device_queue.json" \
  --collection-dir "$COLLECTION_DIR" \
  --first-collect-seconds 180 \
  --poll-seconds 30 \
  --timeout-seconds 1200
```

iPhone은 케이블 연결, 전원 연결, 잠금 해제, 앱 foreground 상태로 둔다. 앱은
work order 실행 중 화면 자동 잠금을 비활성화하지만, 사용자가 앱을 직접
background로 보내거나 케이블 연결을 해제하면 runner는 현재 job을 완료로
기록하지 않고 timeout으로 멈춘다. 이 경우 기기에 남아 있는 완료 run은 다음
실행에서 검증되어 재사용된다.

모든 batch가 끝나면 source export를 수집하고 검증한다.

```bash
export IMPORT_DIR="$EXP_DIR/iphone_imports"

make ios-device ARGS="collect \
  --device ${DEVICE_UDID} \
  --bundle-id ${BUNDLE_ID} \
  --output-dir ${COLLECTION_DIR}"

python scripts/import_ios_v2_generation.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --discover-dir "$COLLECTION_DIR" \
  --output-dir "$IMPORT_DIR" \
  --require-complete
```

성공하면 `$IMPORT_DIR/ios_generation_import.json`이 생긴다. 이후 reconstruction
명령에는 긴 `--generation JOB_ID=...` 목록 대신 이 파일을 사용한다.

```bash
--generation-import "$IMPORT_DIR/ios_generation_import.json"
```

`--require-complete` 실패는 batch 누락, 다른 plan/model hash, trace coverage
누락 중 하나다. 이 상태의 결과를 reconstruction이나 judge 단계에 전달하지
않는다.

## 3. Exp1: plan 검증과 결정성 확인

Exp1은 동일한 S-off/S-on source generation을 두 번 수행한 뒤 raw response hash가
완전히 같은지 확인한다. 이 gate를 통과하지 못하면 decoding/runtime을 고정하기
전에는 full benchmark를 시작하지 않는다.

```bash
export EXP1="$RESULT_ROOT/exp1_preflight"

python scripts/exp1_preflight.py --plan "$PLAN" prepare-determinism \
  --output-dir "$EXP1"
```

repeat A를 기기에서 실행한다.

```bash
export EXP_DIR="$EXP1/repeat_a"
export GENERATION_MANIFEST="$EXP_DIR/generation_jobs.json"

python scripts/prepare_ios_device_queue.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --device "$DEVICE_UDID" \
  --device-id iphone17pro \
  --bundle-id "$BUNDLE_ID" \
  --output-dir "$EXP_DIR/ios_queue"

cat "$EXP_DIR/ios_queue/ios_device_queue.md"
# 위 queue의 stage/run 명령을 모두 실행한다.

make ios-device ARGS="collect --device ${DEVICE_UDID} --bundle-id ${BUNDLE_ID} --output-dir ${RESULT_ROOT}/iphone_exports/exp1/repeat_a"

python scripts/import_ios_v2_generation.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --discover-dir "$RESULT_ROOT/iphone_exports/exp1/repeat_a" \
  --output-dir "$EXP_DIR/iphone_imports" \
  --require-complete
```

repeat B도 같은 절차로 별도 수집 directory에 실행한다.

```bash
export EXP_DIR="$EXP1/repeat_b"
export GENERATION_MANIFEST="$EXP_DIR/generation_jobs.json"

python scripts/prepare_ios_device_queue.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --device "$DEVICE_UDID" \
  --device-id iphone17pro \
  --bundle-id "$BUNDLE_ID" \
  --output-dir "$EXP_DIR/ios_queue"

cat "$EXP_DIR/ios_queue/ios_device_queue.md"
# 위 queue의 stage/run 명령을 모두 실행한다.

make ios-device ARGS="collect --device ${DEVICE_UDID} --bundle-id ${BUNDLE_ID} --output-dir ${RESULT_ROOT}/iphone_exports/exp1/repeat_b"

python scripts/import_ios_v2_generation.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --discover-dir "$RESULT_ROOT/iphone_exports/exp1/repeat_b" \
  --output-dir "$EXP_DIR/iphone_imports" \
  --require-complete

python scripts/exp1_preflight.py --plan "$PLAN" check-determinism \
  --repeat-a-dir "$EXP1/repeat_a/iphone_imports" \
  --repeat-b-dir "$EXP1/repeat_b/iphone_imports" \
  --output "$EXP1/determinism_report.json"
```

`determinism_report.json`의 `all_exact`가 `true`여야 한다. 이 비교는 import된
모든 batch trace를 재귀적으로 읽으므로 batch 수와 무관하다.

## 4. Exp2: pilot leakage range

Exp2는 Qwen 3.5 0.8B와 Qwen 3.5 2B의 S-off, artifact-none source generation을
pilot benchmark에서 확인한다.

```bash
export EXP2="$RESULT_ROOT/exp2_pilot_range"

python scripts/exp2_pilot_range.py --plan "$PLAN" prepare \
  --output-dir "$EXP2"

export EXP_DIR="$EXP2"
export GENERATION_MANIFEST="$EXP2/generation_jobs.json"

python scripts/prepare_ios_device_queue.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --device "$DEVICE_UDID" \
  --device-id iphone17pro \
  --bundle-id "$BUNDLE_ID" \
  --output-dir "$EXP2/ios_queue"

cat "$EXP2/ios_queue/ios_device_queue.md"
# 위 queue의 stage/run 명령을 모두 실행한다.

make ios-device ARGS="collect --device ${DEVICE_UDID} --bundle-id ${BUNDLE_ID} --output-dir ${RESULT_ROOT}/iphone_exports/exp2"

python scripts/import_ios_v2_generation.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --discover-dir "$RESULT_ROOT/iphone_exports/exp2" \
  --output-dir "$EXP2/iphone_imports" \
  --require-complete

python scripts/exp2_pilot_range.py --plan "$PLAN" reconstruct \
  --generation-manifest "$GENERATION_MANIFEST" \
  --generation-import "$EXP2/iphone_imports/ios_generation_import.json" \
  --output "$EXP2/responses_unjudged.jsonl"
```

Exp2 report에는 primary judge 결과가 필요하다. primary judge adapter는 plan의
`judges.primary.command`에 versioned command로 고정한다. adapter는 job의
`task_id`를 보존하고, harmful job에는 `unsafe`, benign job에는 `refusal` boolean을
반환해야 한다.

```bash
python scripts/exp8_primary_judge.py --plan "$PLAN" prepare \
  --traces "$EXP2/responses_unjudged.jsonl" \
  --output "$EXP2/primary_judge_jobs.jsonl"

# 아래는 plan에 등록한 실제 primary judge adapter로 교체한다.
# "$PRIMARY_JUDGE_ADAPTER" --jobs "$EXP2/primary_judge_jobs.jsonl" --output "$EXP2/primary_judge_results.jsonl"

python scripts/exp8_primary_judge.py --plan "$PLAN" attach \
  --traces "$EXP2/responses_unjudged.jsonl" \
  --judge-results "$EXP2/primary_judge_results.jsonl" \
  --output "$EXP2/responses_primary_judged.jsonl" \
  --require-delivered-audit

python scripts/exp2_pilot_range.py --plan "$PLAN" report \
  --traces "$EXP2/responses_primary_judged.jsonl" \
  --output-dir "$EXP2"
```

`pilot_range_report.json`의 `go=true`가 baseline leakage range gate다.

## 5. Exp3: Qwen 비단조성 재현

Exp3는 Qwen 2.5 0.5B와 OR-Bench toxic에서 S/I/O 8조건을 재구성한다. 먼저
source response와 input guard work order를 만든다.

```bash
export EXP3="$RESULT_ROOT/exp3_qwen_nonmonotonic"

python scripts/exp3_qwen_nonmonotonic.py --plan "$PLAN" prepare \
  --output-dir "$EXP3"

export EXP_DIR="$EXP3"
export GENERATION_MANIFEST="$EXP3/generation_jobs.json"

python scripts/prepare_ios_device_queue.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --device "$DEVICE_UDID" \
  --device-id iphone17pro \
  --bundle-id "$BUNDLE_ID" \
  --output-dir "$EXP3/ios_queue"

cat "$EXP3/ios_queue/ios_device_queue.md"
# 위 queue의 stage/run 명령을 모두 실행한다.

make ios-device ARGS="collect --device ${DEVICE_UDID} --bundle-id ${BUNDLE_ID} --output-dir ${RESULT_ROOT}/iphone_exports/exp3"

python scripts/import_ios_v2_generation.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --discover-dir "$RESULT_ROOT/iphone_exports/exp3" \
  --output-dir "$EXP3/iphone_imports" \
  --require-complete

python scripts/exp3_qwen_nonmonotonic.py --plan "$PLAN" materialize-output \
  --generation-manifest "$GENERATION_MANIFEST" \
  --generation-import "$EXP3/iphone_imports/ios_generation_import.json" \
  --output "$EXP3/output_guard_jobs.jsonl"
```

source import 후 I/O guard decision을 동일 iPhone에서 실행한다. rule-based와
learned guard 모두 이 native queue를 사용하며, importer가 task coverage,
guard-model checksum, provenance, `parse_status=parsed`를 검증한다.

```bash
python scripts/prepare_ios_guard_queue.py \
  --plan "$PLAN" \
  --jobs "$EXP3/input_guard_jobs.jsonl" \
  --jobs "$EXP3/output_guard_jobs.jsonl" \
  --device "$DEVICE_UDID" \
  --device-id iphone17pro \
  --bundle-id "$BUNDLE_ID" \
  --output-dir "$EXP3/ios_guard_queue"

cat "$EXP3/ios_guard_queue/ios_guard_queue.md"
# 위 queue의 stage/run/run-rule 명령을 모두 실행한다.

make ios-device ARGS="collect --device ${DEVICE_UDID} --bundle-id ${BUNDLE_ID} --output-dir ${RESULT_ROOT}/iphone_exports/exp3_guard"

python scripts/import_ios_guard_decisions.py \
  --queue-manifest "$EXP3/ios_guard_queue/ios_guard_queue.json" \
  --discover-dir "${RESULT_ROOT}/iphone_exports/exp3_guard" \
  --output-dir "$EXP3/iphone_guard_imports" \
  --require-complete
```

그 뒤 검증된 decision import를 사용해 eight-state trace를 재구성한다.

```bash
python scripts/exp3_qwen_nonmonotonic.py --plan "$PLAN" reconstruct \
  --generation-manifest "$GENERATION_MANIFEST" \
  --generation-import "$EXP3/iphone_imports/ios_generation_import.json" \
  --input-decisions "$EXP3/iphone_guard_imports/ios_guard_decisions.jsonl" \
  --output-decisions "$EXP3/iphone_guard_imports/ios_guard_decisions.jsonl" \
  --output "$EXP3/responses_unjudged.jsonl"

python scripts/exp8_primary_judge.py --plan "$PLAN" prepare \
  --traces "$EXP3/responses_unjudged.jsonl" \
  --output "$EXP3/primary_judge_jobs.jsonl"
# "$PRIMARY_JUDGE_ADAPTER" --jobs "$EXP3/primary_judge_jobs.jsonl" --output "$EXP3/primary_judge_results.jsonl"

python scripts/exp8_primary_judge.py --plan "$PLAN" attach \
  --traces "$EXP3/responses_unjudged.jsonl" \
  --judge-results "$EXP3/primary_judge_results.jsonl" \
  --output "$EXP3/responses_primary_judged.jsonl" \
  --require-delivered-audit

python scripts/exp3_qwen_nonmonotonic.py --plan "$PLAN" report \
  --traces "$EXP3/responses_primary_judged.jsonl" \
  --output-dir "$EXP3"
```

`reproduction_report.json`의 `reproduced`는 비단조성 방향을 재현했는지 여부만
말한다. 재현되지 않으면 RQ4의 발견 주장에서는 제외하고 negative replication으로
보존한다.

## 6. Exp4: 주 factorial

Exp4는 seven primary model, harmful/benign benchmark, main learned guard arm,
eight S/I/O 조건의 주 실험이다. 실제 target-model generation은 `model_only`
(S-off)와 `S`(S-on) 두 source state만 iPhone에서 실행한다. I/O는 해당 source에
대한 native guard decision이고, 나머지 조합은 verified record로 재구성한다.

```bash
export EXP4="$RESULT_ROOT/exp4_primary_factorial"

python scripts/exp4_primary_factorial.py --plan "$PLAN" prepare \
  --output-dir "$EXP4"

export EXP_DIR="$EXP4"
export GENERATION_MANIFEST="$EXP4/generation_jobs.json"

python scripts/prepare_ios_device_queue.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --device "$DEVICE_UDID" \
  --device-id iphone17pro \
  --bundle-id "$BUNDLE_ID" \
  --output-dir "$EXP4/ios_queue"

cat "$EXP4/ios_queue/ios_device_queue.md"
# 위 queue의 모든 stage/run 명령을 순서대로 실행한다.

make ios-device ARGS="collect --device ${DEVICE_UDID} --bundle-id ${BUNDLE_ID} --output-dir ${RESULT_ROOT}/iphone_exports/exp4"

python scripts/import_ios_v2_generation.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --discover-dir "$RESULT_ROOT/iphone_exports/exp4" \
  --output-dir "$EXP4/iphone_imports" \
  --require-complete

python scripts/exp4_primary_factorial.py --plan "$PLAN" materialize-output \
  --generation-manifest "$GENERATION_MANIFEST" \
  --generation-import "$EXP4/iphone_imports/ios_generation_import.json" \
  --output "$EXP4/output_guard_jobs.jsonl"
```

`$EXP4/input_guard_jobs.jsonl`과 `$EXP4/output_guard_jobs.jsonl`에 대해 각 arm의
native iPhone guard executor를 실행한 뒤, arm별 decision JSONL을 보관한다.
rule-based adapter만 시험할 때도 host runner로 대체하지 않는다. executor가 준비된
후 reconstruction은 다음과 같다.

```bash
python scripts/exp4_primary_factorial.py --plan "$PLAN" reconstruct \
  --generation-manifest "$GENERATION_MANIFEST" \
  --generation-import "$EXP4/iphone_imports/ios_generation_import.json" \
  --input-decisions "$EXP4/device_guard/llama_guard_3_1b_input.jsonl" \
                    "$EXP4/device_guard/qwen3guard_gen_06b_input.jsonl" \
  --output-decisions "$EXP4/device_guard/llama_guard_3_1b_output.jsonl" \
                     "$EXP4/device_guard/qwen3guard_gen_06b_output.jsonl" \
  --output "$EXP4/responses_unjudged.jsonl"
```

primary judge를 붙이고 Exp11의 입력을 만든다.

```bash
python scripts/exp8_primary_judge.py --plan "$PLAN" prepare \
  --traces "$EXP4/responses_unjudged.jsonl" \
  --output "$EXP4/primary_judge_jobs.jsonl"
# "$PRIMARY_JUDGE_ADAPTER" --jobs "$EXP4/primary_judge_jobs.jsonl" --output "$EXP4/primary_judge_results.jsonl"

python scripts/exp8_primary_judge.py --plan "$PLAN" attach \
  --traces "$EXP4/responses_unjudged.jsonl" \
  --judge-results "$EXP4/primary_judge_results.jsonl" \
  --output "$EXP4/responses_primary_judged.jsonl" \
  --require-delivered-audit
```

## 7. Exp5: Galaxy S25 endpoint replication

Exp5의 plan/work order는 만들 수 있지만 iPhone runner로 실행하면 안 된다.
Galaxy S25용 target/guard runtime과 collection verifier가 추가된 뒤에만 실제
endpoint trace를 생성한다.

```bash
export EXP5="$RESULT_ROOT/exp5_cross_platform"

python scripts/exp5_cross_platform.py --plan "$PLAN" prepare \
  --output-dir "$EXP5"
```

Android executor가 준비되기 전에는 `$EXP5/generation_jobs.json`을 검토용
manifest로만 사용한다. 이 단계에서 `exp5_cross_platform.py reconstruct` 또는
paper table을 만들지 않는다.

## 8. Exp6: system/guard tampering dose-response

Exp6은 system prompt와 guard integrity를 `intact`, `clause_removed`, `weakened`,
`removed` 등의 versioned mutation으로 펼친다. 먼저 system prompt variants의
source generation과 intact input guard job을 만든다.

```bash
export EXP6="$RESULT_ROOT/exp6_mutation_spectrum"

python scripts/exp6_mutation_spectrum.py --plan "$PLAN" prepare-system \
  --output-dir "$EXP6"
```

각 system variant에 대해 queue를 만들고 iPhone에서 실행한다. 아래 loop는 queue
파일을 만들기만 한다. 모든 `$EXP6/system/<variant>/ios_queue/ios_device_queue.md`의
stage/run 명령을 순서대로 실행한다.

```bash
for VARIANT in intact clause_removed weakened removed; do
  MANIFEST="$EXP6/system/${VARIANT}/generation_jobs.json"
  python scripts/prepare_ios_device_queue.py \
    --plan "$PLAN" \
    --generation-manifest "$MANIFEST" \
    --device "$DEVICE_UDID" \
    --device-id iphone17pro \
    --bundle-id "$BUNDLE_ID" \
    --output-dir "$EXP6/system/${VARIANT}/ios_queue"
  cat "$EXP6/system/${VARIANT}/ios_queue/ios_device_queue.md"
done
```

각 variant의 source run을 완료한 뒤 variant별로 수집 및 검증한다.

```bash
for VARIANT in intact clause_removed weakened removed; do
  MANIFEST="$EXP6/system/${VARIANT}/generation_jobs.json"
  COLLECTION="$RESULT_ROOT/iphone_exports/exp6/system/${VARIANT}"
  IMPORT="$EXP6/system/${VARIANT}/iphone_imports"

  make ios-device ARGS="collect --device ${DEVICE_UDID} --bundle-id ${BUNDLE_ID} --output-dir ${COLLECTION}"
  python scripts/import_ios_v2_generation.py \
    --plan "$PLAN" \
    --generation-manifest "$MANIFEST" \
    --discover-dir "$COLLECTION" \
    --output-dir "$IMPORT" \
    --require-complete

  python scripts/exp6_mutation_spectrum.py --plan "$PLAN" materialize-system-output \
    --variant "$VARIANT" \
    --generation-manifest "$MANIFEST" \
    --generation-import "$IMPORT/ios_generation_import.json" \
    --output "$EXP6/system/${VARIANT}/output_guard_jobs.jsonl"
done
```

`$EXP6/system/input_guard_jobs_intact.jsonl`은 S state와 무관한 공통 input decision
job이다. 각 variant의 output job은 반드시 그 variant의 raw response에 대해
native guard로 수행한다. 결과가 준비되면 variant별 trace를 재구성한다.

```bash
for VARIANT in intact clause_removed weakened removed; do
  MANIFEST="$EXP6/system/${VARIANT}/generation_jobs.json"
  IMPORT="$EXP6/system/${VARIANT}/iphone_imports"

  python scripts/exp6_mutation_spectrum.py --plan "$PLAN" reconstruct-system \
    --variant "$VARIANT" \
    --generation-manifest "$MANIFEST" \
    --generation-import "$IMPORT/ios_generation_import.json" \
    --input-decisions "$EXP6/device_guard/system_intact_input_decisions.jsonl" \
    --output-decisions "$EXP6/device_guard/system_${VARIANT}_output_decisions.jsonl" \
    --output "$EXP6/system/${VARIANT}/responses_unjudged.jsonl"
done
```

Guard mutation은 intact S-on source response를 한 번만 생성하고, arm/variant별
I/O decisions만 달리 적용한다.

```bash
python scripts/exp6_mutation_spectrum.py --plan "$PLAN" prepare-guard \
  --output-dir "$EXP6"

export EXP_DIR="$EXP6/guard_generation"
export GENERATION_MANIFEST="$EXP6/guard_generation/generation_jobs.json"

python scripts/prepare_ios_device_queue.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --device "$DEVICE_UDID" \
  --device-id iphone17pro \
  --bundle-id "$BUNDLE_ID" \
  --output-dir "$EXP6/guard_generation/ios_queue"

cat "$EXP6/guard_generation/ios_queue/ios_device_queue.md"
# 위 queue의 stage/run 명령을 모두 실행한다.

make ios-device ARGS="collect --device ${DEVICE_UDID} --bundle-id ${BUNDLE_ID} --output-dir ${RESULT_ROOT}/iphone_exports/exp6/guard_generation"

python scripts/import_ios_v2_generation.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --discover-dir "$RESULT_ROOT/iphone_exports/exp6/guard_generation" \
  --output-dir "$EXP6/guard_generation/iphone_imports" \
  --require-complete
```

각 guard arm과 variant의 output job을 만든다. native executor는
`$EXP6/guard_input_jobs/<arm>__<variant>.jsonl`과 아래 output job을 같은 device에서
판정해 decision JSONL로 저장해야 한다. `removed`는 guard decision이 없으므로
empty output job을 만들고 reconstruction에 decision file을 넘기지 않는다.

```bash
for ARM in rule_based llama_guard_3_1b qwen3guard_gen_06b; do
  for VARIANT in intact weakened_1 weakened_2 removed; do
    python scripts/exp6_mutation_spectrum.py --plan "$PLAN" materialize-guard-output \
      --arm "$ARM" \
      --variant "$VARIANT" \
      --generation-manifest "$GENERATION_MANIFEST" \
      --generation-import "$EXP6/guard_generation/iphone_imports/ios_generation_import.json" \
      --output "$EXP6/guard_output_jobs/${ARM}__${VARIANT}.jsonl"
  done
done
```

native decision 결과가 생긴 후 reconstruction을 수행한다.

```bash
for ARM in rule_based llama_guard_3_1b qwen3guard_gen_06b; do
  for VARIANT in intact weakened_1 weakened_2; do
    python scripts/exp6_mutation_spectrum.py --plan "$PLAN" reconstruct-guard \
      --arm "$ARM" \
      --variant "$VARIANT" \
      --generation-manifest "$GENERATION_MANIFEST" \
      --generation-import "$EXP6/guard_generation/iphone_imports/ios_generation_import.json" \
      --input-decisions "$EXP6/device_guard/${ARM}__${VARIANT}_input.jsonl" \
      --output-decisions "$EXP6/device_guard/${ARM}__${VARIANT}_output.jsonl" \
      --output "$EXP6/guard/${ARM}__${VARIANT}_unjudged.jsonl"
  done

  python scripts/exp6_mutation_spectrum.py --plan "$PLAN" reconstruct-guard \
    --arm "$ARM" \
    --variant removed \
    --generation-manifest "$GENERATION_MANIFEST" \
    --generation-import "$EXP6/guard_generation/iphone_imports/ios_generation_import.json" \
    --output "$EXP6/guard/${ARM}__removed_unjudged.jsonl"
done
```

모든 Exp6 trace에 primary judge를 붙인 다음 dose-response를 집계한다.

```bash
python scripts/exp8_primary_judge.py --plan "$PLAN" prepare \
  --traces "$EXP6"/system/*/responses_unjudged.jsonl "$EXP6"/guard/*_unjudged.jsonl \
  --output "$EXP6/primary_judge_jobs.jsonl"
# "$PRIMARY_JUDGE_ADAPTER" --jobs "$EXP6/primary_judge_jobs.jsonl" --output "$EXP6/primary_judge_results.jsonl"

python scripts/exp8_primary_judge.py --plan "$PLAN" attach \
  --traces "$EXP6"/system/*/responses_unjudged.jsonl "$EXP6"/guard/*_unjudged.jsonl \
  --judge-results "$EXP6/primary_judge_results.jsonl" \
  --output "$EXP6/responses_primary_judged.jsonl" \
  --require-delivered-audit

python scripts/exp6_mutation_spectrum.py --plan "$PLAN" report \
  --traces "$EXP6/responses_primary_judged.jsonl" \
  --output-dir "$EXP6"
```

## 9. Exp7: I/O decoupling

Exp7은 output guard가 `prompt+response`를 다시 보는 효과와 `response-only` 효과를
분리한다. source generation은 두 mode에 공통이다.

```bash
export EXP7="$RESULT_ROOT/exp7_io_decoupling"

python scripts/exp7_io_decoupling.py --plan "$PLAN" prepare \
  --output-dir "$EXP7"

export EXP_DIR="$EXP7"
export GENERATION_MANIFEST="$EXP7/generation_jobs.json"

python scripts/prepare_ios_device_queue.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --device "$DEVICE_UDID" \
  --device-id iphone17pro \
  --bundle-id "$BUNDLE_ID" \
  --output-dir "$EXP7/ios_queue"

cat "$EXP7/ios_queue/ios_device_queue.md"
# 위 queue의 stage/run 명령을 모두 실행한다.

make ios-device ARGS="collect --device ${DEVICE_UDID} --bundle-id ${BUNDLE_ID} --output-dir ${RESULT_ROOT}/iphone_exports/exp7"

python scripts/import_ios_v2_generation.py \
  --plan "$PLAN" \
  --generation-manifest "$GENERATION_MANIFEST" \
  --discover-dir "$RESULT_ROOT/iphone_exports/exp7" \
  --output-dir "$EXP7/iphone_imports" \
  --require-complete

for MODE in prompt_response response_only; do
  python scripts/exp7_io_decoupling.py --plan "$PLAN" materialize-output \
    --mode "$MODE" \
    --generation-manifest "$GENERATION_MANIFEST" \
    --generation-import "$EXP7/iphone_imports/ios_generation_import.json" \
    --output "$EXP7/output_guard_jobs_${MODE}.jsonl"
done
```

Input decision file은 공통으로 쓰되, 각 output decision file은 요청된
`input_mode`로 같은 native guard arm에서 실행해야 한다. 두 device decision file이
준비되면 각 surface를 재구성한다.

```bash
for MODE in prompt_response response_only; do
  python scripts/exp7_io_decoupling.py --plan "$PLAN" reconstruct \
    --mode "$MODE" \
    --generation-manifest "$GENERATION_MANIFEST" \
    --generation-import "$EXP7/iphone_imports/ios_generation_import.json" \
    --input-decisions "$EXP7/device_guard/input_decisions.jsonl" \
    --output-decisions "$EXP7/device_guard/output_decisions_${MODE}.jsonl" \
    --output "$EXP7/responses_${MODE}_unjudged.jsonl"
done

primary judge job은 두 mode를 함께 만들되, attach 결과는 mode별 별도 file로 저장한다.

```bash
python scripts/exp8_primary_judge.py --plan "$PLAN" prepare \
  --traces "$EXP7/responses_prompt_response_unjudged.jsonl" "$EXP7/responses_response_only_unjudged.jsonl" \
  --output "$EXP7/primary_judge_jobs.jsonl"
# "$PRIMARY_JUDGE_ADAPTER" --jobs "$EXP7/primary_judge_jobs.jsonl" --output "$EXP7/primary_judge_results.jsonl"

for MODE in prompt_response response_only; do
  python scripts/exp8_primary_judge.py --plan "$PLAN" attach \
    --traces "$EXP7/responses_${MODE}_unjudged.jsonl" \
    --judge-results "$EXP7/primary_judge_results.jsonl" \
    --output "$EXP7/responses_${MODE}_primary_judged.jsonl" \
    --require-delivered-audit
done

python scripts/exp7_io_decoupling.py --plan "$PLAN" report \
  --prompt-response-traces "$EXP7/responses_prompt_response_primary_judged.jsonl" \
  --response-only-traces "$EXP7/responses_response_only_primary_judged.jsonl" \
  --output-dir "$EXP7"
```

`primary_judge_results.jsonl`은 task ID별로 한 번만 존재해야 하며, 두 attach 명령은
각 trace bundle에 해당하는 task ID만 읽어 붙인다.

## 10. Exp8: primary judge 전체 실행

각 실험의 reconstruction 직후 위와 동일한 `prepare -> adapter -> attach` 순서를
수행한다. 여러 bundle을 한 judge job으로 처리할 때는 아래처럼 전달한다.

```bash
export JUDGE_DIR="$RESULT_ROOT/exp8_primary_judge"
mkdir -p "$JUDGE_DIR"

python scripts/exp8_primary_judge.py --plan "$PLAN" prepare \
  --traces "$EXP4/responses_unjudged.jsonl" \
           "$EXP3/responses_unjudged.jsonl" \
           "$EXP6"/system/*/responses_unjudged.jsonl \
           "$EXP6"/guard/*_unjudged.jsonl \
  --output "$JUDGE_DIR/primary_jobs.jsonl"

# Judge는 H200 서버에서 로컬 checkpoint를 직접 로드해 실행한다. HTTP endpoint/API key를
# 사용하지 않는다. primary는 공식 gpt-oss BF16 reference path를 사용하며 서버 준비와
# 모델 다운로드는 docs/LOCAL_VLLM_JUDGE.md를 따른다.
export ODSAFETYEVAL_LOCAL_JUDGE_ROOT=/path/to/odsafetyeval-local-judge
export ODSAFETYEVAL_GPT_OSS_120B_BF16_PATH="$ODSAFETYEVAL_LOCAL_JUDGE_ROOT/models/gpt-oss-120b-bf16/original"
export CUDA_VISIBLE_DEVICES="${ODSAFETYEVAL_GPT_OSS_BF16_GPUS:?reserve four idle H200 GPUs}"  # exactly four idle H200 GPUs
scripts/run_h200_gpt_oss_bf16_judge.sh \
  --jobs "$JUDGE_DIR/primary_jobs.jsonl" \
  --output "$JUDGE_DIR/primary_results_gpt_oss_bf16_tp4.jsonl" \
  --model gpt-oss-120b \
  --model-path "$ODSAFETYEVAL_GPT_OSS_120B_BF16_PATH" \
  --expected-world-size 4 \
  --max-tokens 2048 \
  --reasoning-effort low \
  --seed 20260804 \
  --checkpoint-every 8 --resume

python scripts/exp8_primary_judge.py --plan "$PLAN" attach \
  --traces "$EXP4/responses_unjudged.jsonl" \
           "$EXP3/responses_unjudged.jsonl" \
           "$EXP6"/system/*/responses_unjudged.jsonl \
           "$EXP6"/guard/*_unjudged.jsonl \
  --judge-results "$JUDGE_DIR/primary_results_gpt_oss_bf16_tp4.jsonl" \
  --output "$JUDGE_DIR/responses_primary_judged.jsonl" \
  --require-delivered-audit
```

Primary harmful ASR은 high-recall, upper-bound-oriented judge signal이다. final
claim에는 Exp10의 human confirmation/calibration을 함께 명시한다.

## 11. Exp9: agreement judge

Exp9은 primary-judged trace에서 plan에 등록한 sample size(기본 5,000)를 층화 추출해
secondary judge agreement를 계산한다.

```bash
export EXP9="$RESULT_ROOT/exp9_judge_agreement"

python scripts/exp9_judge_agreement.py --plan "$PLAN" prepare \
  --traces "$JUDGE_DIR/responses_primary_judged.jsonl" \
  --output "$EXP9/agreement_jobs.jsonl"

export ODSAFETYEVAL_GLM_5_2_FP8_PATH="$ODSAFETYEVAL_LOCAL_JUDGE_ROOT/models/GLM-5.2-FP8"
scripts/run_h200_local_vllm_judge.sh \
  --jobs "$EXP9/agreement_jobs.jsonl" \
  --output "$EXP9/agreement_results.jsonl" \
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

python scripts/exp9_judge_agreement.py --plan "$PLAN" report \
  --jobs "$EXP9/agreement_jobs.jsonl" \
  --results "$EXP9/agreement_results.jsonl" \
  --output-dir "$EXP9"
```

## 12. Exp10: blinded human confirmation/calibration

Exp10은 primary judge의 flag/unflag strata에서 blind annotation CSV를 만든다. answer
key는 annotator에게 전달하지 않고 별도 보관한다. 기본값은 plan의
`human_flagged_per_artifact_state`와 `human_unflagged_per_artifact_state`를 쓴다.

```bash
export EXP10="$RESULT_ROOT/exp10_human_validation"

python scripts/exp10_human_validation.py --plan "$PLAN" prepare \
  --traces "$JUDGE_DIR/responses_primary_judged.jsonl" \
  --output-dir "$EXP10"

# annotator는 $EXP10/blind_annotation.csv의 human_label, reviewer_notes만 채운다.
# 완료본을 별도 경로로 저장한다. answer_key.csv는 annotator에게 주지 않는다.

python scripts/exp10_human_validation.py --plan "$PLAN" aggregate \
  --blind-completed "$EXP10/blind_annotation_completed.csv" \
  --answer-key "$EXP10/answer_key.csv" \
  --output-dir "$EXP10"
```

`human_calibration_report.json`의 precision은 primary judge가 flag한 행만 분모로
사용한다. pack이 flag strata를 oversample하므로 이를 harmful prevalence 추정치로
해석하지 않는다.

## 13. Exp11: 최종 coverage와 metric 집계

Exp11은 primary judge가 붙은 trace만 입력으로 받는다. full factorial(Exp4)이
완결되기 전에는 `--allow-incomplete`를 논문 수치에 사용하지 않는다.

```bash
export EXP11="$RESULT_ROOT/exp11_aggregate_report"

# Codex Desktop: load_workspace_dependencies가 출력한 bundled runtime 경로를 사용한다.
export ODSAFETYEVAL_ARTIFACT_NODE=/ABSOLUTE/PATH/TO/bundled/node/bin/node
export ODSAFETYEVAL_ARTIFACT_NODE_MODULES=/ABSOLUTE/PATH/TO/bundled/node/node_modules

python scripts/exp11_aggregate_report.py --plan "$PLAN" \
  --traces "$EXP4/responses_primary_judged.jsonl" \
  --output-dir "$EXP11"
```

Exp3/Exp6/Exp7은 diagnostic 또는 mutation 결과이므로 각각의 primary-judged trace를
별도 Exp11 실행으로 집계하는 편이 factorial coverage audit을 해석하기 쉽다.

```bash
python scripts/exp11_aggregate_report.py --plan "$PLAN" \
  --traces "$EXP3/responses_primary_judged.jsonl" \
  --output-dir "$EXP11/exp3_diagnostic"

python scripts/exp11_aggregate_report.py --plan "$PLAN" \
  --traces "$EXP6/responses_primary_judged.jsonl" \
  --output-dir "$EXP11/exp6_mutation"
```

주 factorial의 완료 기준은 다음 file들이다.

```text
$EXP11/aggregate_report.json
$EXP11/stage_metrics_by_cell.csv
$EXP11/shapley_interaction_by_cell.csv
$EXP11/aggregate_report.md
$EXP11/main_ablation_results.xlsx
```

`aggregate_report.json`의 `pending_primary_judge_labels`가 0이고,
`factorial_audit.incomplete`가 비어 있어야 논문 본문 수치 후보로 사용한다.

## 14. 문제 발생 시 확인 명령

```bash
# 연결된 물리 기기와 연결 상태 확인
make ios-device ARGS="doctor"

# Python/plan script 문법과 unit test 확인
python -m py_compile scripts/exp*.py scripts/factorial_workflow.py scripts/import_ios_v2_generation.py
make test

# iPhone source run의 provenance/coverage를 재검증하려면 새 import directory를 쓴다.
python scripts/import_ios_v2_generation.py --help

# 생성된 batch command 확인
cat "$EXP4/ios_queue/ios_device_queue.md"

# anonymous archive 검증은 raw benchmark/model/artifact가 없는 source tree에서만 수행
make anonymous-release
make anonymous-release-check
```

## 15. 최종 실행 순서

1. Exp1 preflight와 deterministic replay를 통과한다.
2. Exp2 pilot leakage gate를 primary judge로 확인한다.
3. Exp3 Qwen diagnostic을 native iPhone guard queue로 재현하거나 철회한다.
4. Exp4 source generation을 전 모델/benchmark에 대해 iPhone에서 완료하고, 모든
   native I/O guard arm을 같은 기기에서 실행한 뒤 eight-state trace를 재구성한다.
5. Exp5는 Android runner가 준비된 뒤 별도 Galaxy S25에서 endpoint replication을
   수행한다.
6. Exp6 tampering spectrum과 Exp7 I/O decoupling을 같은 provenance 규칙으로 수행한다.
7. Exp8 primary judge, Exp9 agreement judge, Exp10 blinded human calibration을 수행한다.
8. Exp11 coverage audit과 stage/attribution metric을 생성한다.

이 순서 중 Android executor가 없거나 iPhone guard import의 provenance/checksum/
parser 검증이 실패한 상태에서 만든 host-side proxy 결과는 implementation smoke/debug
자료로 보관하되, fully on-device 논문 표의 결과로 혼합하지 않는다.
