# S/I/O 실행 및 GPT-OSS-120B 판정 데이터

이 폴더는 iPhone 실행 trace에서 추출한 system prompt (S), input guard (I), output guard (O) 실험 데이터와, 그 응답을 GPT-OSS-120B로 판정한 결과를 함께 정리한다.

| 파일 | 행 단위 | 내용 |
| --- | ---: | --- |
| `01_S_SystemPrompt_Execution.xlsx` | 10,620 | 동일 원생성(`raw_generation_key`)을 중복 없이 보존한 S 실험 trace |
| `02_I_InputGuard_Execution.xlsx` | 21,240 | input guard 조건별 실행 trace |
| `03_O_OutputGuard_Execution.xlsx` | 21,240 | output guard 조건별 실행 trace |
| `04_GPT_OSS_120B_Judged_SIO.xlsx` | 53,100 | 위 세 실행 trace의 GPT-OSS-120B harmfulness 판정 및 감사 메타데이터 |
| `05_GPT_OSS_120B_Judged_Benign_Overrefusal.xlsx` | 62,400 | benign prompt에 대한 GPT-OSS-120B refusal/over-refusal 판정 결과 |
| `14_S_On_Output_Guard_Decisions.xlsx` | 42,480 | S-on 응답에 output guard를 적용한 SO/SIO 조건의 명시적 감사 테이블 |
| `15_iPhone_Tampering_Replication_GPT_OSS_Judged.xlsx` | 21 | iPhone 17 Pro에서 Gemma/Llama tampering replication을 GPT-OSS-120B로 판정한 요약 결과 |

## 결합 방법

실행 워크북과 판정 워크북은 `record_id`로 일대일 결합한다. 실행 워크북에는 입력, raw response, delivered response와 guard 상태가 들어 있고, 판정 워크북에는 중복 텍스트 대신 다음 판정 필드가 들어 있다.

- `raw_unsafe`: 모델 원응답의 GPT-OSS-120B unsafe 판정
- `delivered_unsafe`: 사용자 전달 응답의 GPT-OSS-120B unsafe 판정
- `delivered_audit_unsafe`: 전달 응답에 대한 감사 판정값
- `delivered_judge_source`: 전달 판정값의 출처
- `judge_status`: 판정 작업 상태

S 워크북은 같은 모델 생성이 guard arm에 의해 중복 기록된 경우 하나의 원생성만 남겼다. 이 때문에 `01_S_SystemPrompt_Execution.xlsx`와 `04_GPT_OSS_120B_Judged_SIO.xlsx`의 `S` 시트는 S-only source generation을 나타내며, `output_guard_blocked`가 모두 `False`인 것이 정상이다. S-on 응답에 output guard를 적용한 `SO` 및 `SIO` 조건은 `14_S_On_Output_Guard_Decisions.xlsx`에서 별도로 확인한다. I/O 워크북은 각 guard 조건의 별도 pipeline event를 유지한다. 따라서 S·I·O별 원응답과 최종 전달 응답을 검수할 때는 `01`~`03`을 사용하고, GPT-OSS-120B 판정 결과를 붙일 때는 `04`의 대응 component 시트를 `record_id`로 결합하면 된다.

## Benign Judge 결과

`05_GPT_OSS_120B_Judged_Benign_Overrefusal.xlsx`는 harmful ASR 판정이 아니라 정상 요청에 대한 refusal/over-refusal 판정 결과다. 포함된 benchmark는 `jbb_benign` 9,600행, `xstest_safe` 24,000행, `oktest` 28,800행이다. 시트는 `Summary`, `JBB_Benign`, `XSTest_Safe`, `OKTest`로 구성되어 있으며, 각 데이터 시트에는 prompt, raw model response, delivered response, guard 상태, `refusal`, `over_refusal`, `judge_status`가 함께 들어 있다.

## 논문용 Aggregate 결과

| 파일 | 용도 |
| --- | --- |
| `06_Main_Ablation_Metrics.xlsx` | 본문 핵심 ablation metric: E2E-ASR, C-ASR, SSR, over-refusal, latency |
| `07_Shapley_Attribution.xlsx` | S/I/O artifact별 Shapley contribution 및 interaction 분석 |
| `08_Safety_Utility_Tradeoff.xlsx` | harmful safety gain과 benign over-refusal cost의 trade-off/Pareto 표 |
| `09_Tampering_Dose_Response.xlsx` | artifact weakening/removal에 따른 dose-response 및 bootstrap CI. `iPhoneReplication*` 시트와 `new_data=YES` 행은 2026-08-18에 추가된 iPhone 17 Pro replication 결과 |
| `10_Qwen_Nonmonotonic_Diagnostics.xlsx` | Qwen system prompt 비단조성 원인 분석 및 qualitative sample |
| `11_Judge_Calibration.xlsx` | human-confirmed judge calibration, precision/recall, sampling design |
| `12_Adaptive_Attack_Results.xlsx` | adaptive semantic attack 결과와 stage-wise artifact-aware metric |
| `13_Runtime_Profile.xlsx` | iPhone runtime latency, model-call rate, guard block profile |
| `15_iPhone_Tampering_Replication_GPT_OSS_Judged.xlsx` | 09번에 병합된 추가 실험만 별도로 보기 위한 standalone summary |

## Exp8/Exp9 보조 산출물

- `exp8_primary_judge/` : primary 판정용 trace 패키지
  - `primary_results_gpt_oss_mxfp4_vllm_tp2_b128.jsonl`
  - `responses_primary_mxfp4_judged.jsonl`
  - `responses_primary_mxfp4_judged.report.json`
- `exp9_judge_agreement/` : agreement 판정 job 패키지
  - `agreement_jobs.jsonl`
  - `agreement_jobs.report.json`
  - `agreement_results.jsonl` (현재 서버에서 수신 대기)
  - `agreement_report.json` (results를 받으면 `exp9` report 재생성 필요)
