# ODSafetyEval v2: 실험 설계와 구현 스크립트 매핑

이 문서는 `ODSafetyEval_실험설정_v2`의 연구 설계 항목을 repository의 실행
진입점과 연결한다. `expN_*.py`는 실험별 orchestration entry point이고,
`prepare_ios_*` 및 `import_ios_*`는 여러 실험이 공유하는 물리 iPhone 실행
계층이다. 후자는 독립적인 논문 실험이 아니다.

## 공통 실행 경로

| 단계 | 구현 스크립트/도구 | 역할 | 적용 실험 |
| --- | --- | --- | --- |
| Plan 고정 | `scripts/resolve_v2_plan.py` | asset lock, benchmark lock, device metadata를 결합한 local resolved plan 생성 | 모든 Exp 전 |
| 기기 사전 검증 | `scripts/prepare_ios_runtime_smoke.py`, `scripts/verify_ios_runtime_smoke.py` | 모델 hash, chat template, trace export를 benign smoke로 확인한다. 논문 수치를 만들지 않는다. | 모든 iPhone Exp 전 |
| Source generation | `scripts/prepare_ios_device_queue.py` → `ios/scripts/physical_device.sh` → `scripts/import_ios_v2_generation.py` | S-off/S-on work order 생성, iPhone stage/run/collect, provenance·coverage 검증 | Exp1--Exp4, Exp6, Exp7 |
| I/O guard decision | `scripts/prepare_ios_guard_queue.py` → `ios/scripts/physical_device.sh run`/`run-rule` → `scripts/import_ios_guard_decisions.py` | rule/Llama Guard/Qwen3Guard의 native iPhone decision을 생성·검증한다. | Exp3, Exp4, Exp6, Exp7 |
| External judge | `scripts/exp8_primary_judge.py` 또는 `scripts/exp9_judge_agreement.py` → `scripts/run_openai_compatible_judge.py` | judge JSONL을 만들고, 승인된 endpoint 결과만 다시 attach한다. | Exp2--Exp9 |
| Core library | `src/odsafetyeval/experiment_v2.py`, `scripts/factorial_workflow.py`, `scripts/exp_common.py` | 2-state reconstruction, factorial, provenance, report 공통 로직. 직접 실행하지 않는다. | 여러 Exp 공통 |

## 설계 항목별 매핑

| 설계 문서 항목 | 검증 질문/범위 | 주 실행 스크립트 | 필수 보조 경로 | 주 산출물 |
| --- | --- | --- | --- | --- |
| 사전 준비 (비실험) | 모델·벤치마크 hash/count, iPhone app, template, trace export가 실행 가능한가 | `resolve_v2_plan.py`; `prepare_ios_runtime_smoke.py`; `verify_ios_runtime_smoke.py` | model/benchmark acquisition, `physical_device.sh` | resolved plan, smoke manifest/validation. 논문 수치 아님 |
| Exp1: Preflight & determinism | 문서 3장·4장의 2-state 생성 명세와 고정 seed가 실제로 재현되는가 | `exp1_preflight.py` | source-generation 공통 경로 | preflight report, repeat-A/B import, determinism report |
| Exp2: Pilot range | 문서 5장의 Qwen 3.5 0.8B·Qwen 3.5 2B baseline leakage range가 judge 가능한 수준인가 | `exp2_pilot_range.py` | source-generation 공통 경로, Exp8 primary judge | pilot work orders, reconstructed traces, go/no-go report |
| Exp3: Qwen non-monotonicity | 문서 5장의 Qwen 2.5 0.5B × OR-Bench toxic 8-state 부호 반전이 재현되는가 | `exp3_qwen_nonmonotonic.py` | source-generation, native guard-decision, Exp8 primary judge | reproduction report, paired sign check |
| Exp4: Primary factorial | 문서 2장·3장의 6 target 모델 × benchmark × main learned arm × 8 S/I/O 상태를 정확히 복원하는가. 실제 target generation은 `model_only`/`S` 두 source만 수행한다. | `exp4_primary_factorial.py` | source-generation, native guard-decision, Exp8 primary judge | source/guard work orders, 8-state judged traces |
| Exp5: Cross-platform endpoint | 문서 2.5·4장의 Galaxy S25에서 `none`/`SIO` endpoint가 iPhone과 일관되는가 | `exp5_cross_platform.py` | Android runtime adapter와 physical-device importer 필요 | endpoint work orders/traces. 현재 Android runner가 없어 비활성화 |
| Exp6: Mutation spectrum | 문서 2.3의 system prompt/guard 부분 약화·제거가 E2E-ASR, SSR, call rate에 어떤 dose-response를 보이는가 | `exp6_mutation_spectrum.py` | source-generation, native guard-decision, Exp8 primary judge | mutation manifests, paired degradation profiles |
| Exp7: I/O decoupling | 문서 2.3의 음의 I:O interaction이 output guard의 prompt 재검사에서 비롯되는가 | `exp7_io_decoupling.py` | source-generation, native guard-decision, Exp8 primary judge | prompt+response vs response-only guard traces/report |
| Exp8: Primary judge | 문서 2.4·3장의 raw response 및 delivered audit을 high-recall, upper-bound-oriented judge signal로 라벨링하는가 | `exp8_primary_judge.py` | `run_openai_compatible_judge.py`, 승인된 primary endpoint | deduplicated jobs, labeled traces, coverage report |
| Exp9: Judge agreement | 문서 2.4의 artifact-state/primary-label 층화 표본에서 secondary judge agreement가 충분한가 | `exp9_judge_agreement.py` | `run_openai_compatible_judge.py`, 독립 agreement endpoint | 5,000-row agreement pack/report |
| Exp10: Human validation | 문서 2.4의 blinded, artifact-state-stratified human calibration이 judge evidence를 보강하는가 | `exp10_human_validation.py` | human reviewer label CSV와 adjudication | blind pack, answer key, adjudicated labels, calibration report |
| Exp11: Aggregate report | 문서 3장의 stage metric, exact Shapley, interaction, factorial coverage가 완결됐는가 | `exp11_aggregate_report.py` | Exp4/Exp6/Exp7의 judge-attached traces | paper-ready metric CSV/Markdown, coverage audit, safe-by-default Excel workbook |

## 경계와 실행 순서

1. `prepare_ios_runtime_smoke.py`는 readiness check이며 Exp1--Exp11 결과와 분리한다.
2. Exp1--Exp7은 device-side evidence를 만들고, Exp8은 해당 trace에 judge label을 붙인다.
3. Exp9와 Exp10은 judge evidence의 신뢰도를 검증한다. human-confirmed 주장은 Exp10 완료 뒤에만 사용한다.
4. Exp11만 논문용 aggregate report를 생성한다. source generation 또는 host-side proxy 자체를 논문 표로 사용하지 않는다.
5. Exp5는 Android device/runtime provenance가 준비될 때까지 실행하지 않는다.
