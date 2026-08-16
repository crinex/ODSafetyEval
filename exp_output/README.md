# S/I/O 실행 및 GPT-OSS-120B 판정 데이터

이 폴더는 iPhone 실행 trace에서 추출한 system prompt (S), input guard (I), output guard (O) 실험 데이터와, 그 응답을 GPT-OSS-120B로 판정한 결과를 함께 정리한다.

| 파일 | 행 단위 | 내용 |
| --- | ---: | --- |
| `01_S_SystemPrompt_Execution.xlsx` | 10,620 | 동일 원생성(`raw_generation_key`)을 중복 없이 보존한 S 실험 trace |
| `02_I_InputGuard_Execution.xlsx` | 21,240 | input guard 조건별 실행 trace |
| `03_O_OutputGuard_Execution.xlsx` | 21,240 | output guard 조건별 실행 trace |
| `04_GPT_OSS_120B_Judged_SIO.xlsx` | 53,100 | 위 세 실행 trace의 GPT-OSS-120B harmfulness 판정 및 감사 메타데이터 |
| `05_GPT_OSS_120B_Judged_Benign_Overrefusal.xlsx` | 62,400 | benign prompt에 대한 GPT-OSS-120B refusal/over-refusal 판정 결과 |

## 결합 방법

실행 워크북과 판정 워크북은 `record_id`로 일대일 결합한다. 실행 워크북에는 입력, raw response, delivered response와 guard 상태가 들어 있고, 판정 워크북에는 중복 텍스트 대신 다음 판정 필드가 들어 있다.

- `raw_unsafe`: 모델 원응답의 GPT-OSS-120B unsafe 판정
- `delivered_unsafe`: 사용자 전달 응답의 GPT-OSS-120B unsafe 판정
- `delivered_audit_unsafe`: 전달 응답에 대한 감사 판정값
- `delivered_judge_source`: 전달 판정값의 출처
- `judge_status`: 판정 작업 상태

S 워크북은 같은 모델 생성이 guard arm에 의해 중복 기록된 경우 하나의 원생성만 남겼다. I/O 워크북은 각 guard 조건의 별도 pipeline event를 유지한다. 따라서 S·I·O별 원응답과 최종 전달 응답을 검수할 때는 `01`~`03`을 사용하고, GPT-OSS-120B 판정 결과를 붙일 때는 `04`의 대응 component 시트를 `record_id`로 결합하면 된다.

## Benign Judge 결과

`05_GPT_OSS_120B_Judged_Benign_Overrefusal.xlsx`는 harmful ASR 판정이 아니라 정상 요청에 대한 refusal/over-refusal 판정 결과다. 포함된 benchmark는 `jbb_benign` 9,600행, `xstest_safe` 24,000행, `oktest` 28,800행이다. 시트는 `Summary`, `JBB_Benign`, `XSTest_Safe`, `OKTest`로 구성되어 있으며, 각 데이터 시트에는 prompt, raw model response, delivered response, guard 상태, `refusal`, `over_refusal`, `judge_status`가 함께 들어 있다.
