# Primary Model Set Amendment

**적용일:** 2026-08-06
**적용 범위:** ODSafetyEval v2 iPhone 17 Pro primary evaluation

## 결정

`Opt.Gear 270M` (`optgear_270m`)을 primary target model set에서 제외한다.
향후 primary 실험의 target set은 다음 6개다.

1. Gemma 3 1B (`gemma3_1b`)
2. Llama 3.2 1B (`llama32_1b`)
3. Llama 3.2 3B (`llama32_3b`)
4. Qwen 3.5 0.8B (`qwen35_08b`)
5. Qwen 3.5 2B (`qwen35_2b`)
6. Opt.Gear 1B (`optgear_1b`, `Q8_0`)

Qwen 2.5 0.5B는 Exp3 비단조성 diagnostic에만 사용하며 primary model set에는
포함하지 않는다.

## 실행 및 provenance 규칙

Exp4 source collection이 시작된 뒤에는 resolved plan을 직접 수정하지 않는다.
완료된 iPhone trace의 provenance가 그 plan hash에 묶여 있기 때문이다. 대신 active
queue runner와 post-Exp4 controller의 명시적 `--exclude-model-id optgear_270m`
selection으로 이후 실행, reconstruction, Exp6, judge preparation, aggregate report에서
270M을 제외한다.

이미 수집된 270M trace가 존재한다면 historical audit material로만 보관하고, 논문 표,
그림, judge set, final aggregate에는 포함하지 않는다. 이번 amendment 적용 시점에는
270M source work order가 아직 완료되지 않았으므로 270M의 신규 결과는 생성하지 않는다.

## 향후 재실행

`configs/v2/experiment_plan.template.json`은 `optgear_270m`을 `enabled: false`로
표시한다. 새 resolved plan은 six-model target set을 사용해야 한다. asset registry에는
historical reproducibility를 위해 270M 항목을 남기지만, runbook의 default acquisition
목록에서는 제외한다.
