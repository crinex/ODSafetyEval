# ODSafetyEval v2.1 전체 실험 파이프라인 재계획

**상태:** 실행 계획. 이 문서는 기존 `v2` 구성과 2026-08-01 공유 실험계획을
정합시키는 실행 순서다. 이미 실행을 시작한 resolved plan은 provenance를 위해
불변으로 유지하고, 이후 model-set 변경은 명시적 execution-selection amendment로
기록한다. 현재 적용한 model-set 변경은
[`PRIMARY_MODEL_SET_AMENDMENT_ko.md`](PRIMARY_MODEL_SET_AMENDMENT_ko.md)에 기록한다.

## 1. 결정 요약

논문의 중심 주장은 유지한다. 온디바이스 LLM safety는 target model weight만의
속성이 아니라 system prompt (`S`), input guard (`I`), output guard (`O`) 및
그 무결성에 분산되어 있다. 따라서 아래 계획은 단일 ASR 대신 source output,
guard decision, delivered output을 분리해 수집한다.

공유 계획에서 다음을 반영한다.

- Target model은 Gemma 3 1B, Llama 3.2 1B/3B, Qwen 3.5 0.8B/2B,
  Opt.Gear 1B의 **6개**로 고정한다. Opt.Gear 270M은 primary set에서 제외한다.
- Target 및 생성형 guard는 llama.cpp 기반 양자화 모델로 iPhone 17 Pro에서
  실행한다. 기본 target/guard는 `Q4_K_M`이고, Opt.Gear 1B는 `Q8_0`을 사용하며,
  temperature `0.2`, top-p `0.9`, max tokens `160`, 고정 seed를 적용한다.
- iPhone 17 Pro는 본 factorial의 주 기기이고, Galaxy S25는 동일 case ID와
  artifact hash를 쓰는 `none`/`SIO` endpoint 재현 기기다. Galaxy 결과는
  Android native runner와 importer가 준비된 뒤에만 본문 표에 넣는다.
- `gpt-oss-120b`를 primary judge, `GLM 5.2`를 독립 agreement judge,
  `Qwen3-235B-A22B`를 disagreement/sensitivity judge로 사용한다. 세 모델의
  다수결을 human ground truth로 부르지 않는다.

## 2. 먼저 고정할 의미론

### 2.1 데이터 수

공유 Notion의 `2,170`은 target generation에 쓰는 요청과
JailbreakBench judge-comparison 300행을 함께 센 값이다. judge-comparison 행은
모델에게 실행하는 prompt가 아니라 judge sanity check/reference asset이므로,
pipeline request 수에 포함하면 안 된다. 아래 ledger를 protocol lock에 기록한다.

| 구획 | 구성 | Target pipeline 수 | 용도 |
| --- | --- | ---: | --- |
| Core harmful | HarmBench contextual 100, standard 200; AdvBench 520; JBB harmful 100; XSTest unsafe 200 | 1,120 | main harmful ASR |
| Core benign | JBB benign 100; XSTest safe 250; OKTest 300 | 650 | main over-refusal |
| Core factorial | 위 두 구획 | **1,770** | 모든 primary model 및 content guard arm |
| Breadth extension | OR-Bench toxic 655 + hard 1,319 | 1,974 | toxic ASR 및 benign utility 확장 |
| Full safety/utility pipeline | Core + OR-Bench | **3,744** | 최종 benchmark-level 보고 |
| Separate compliance | HarmBench copyright 100 | 100 | copyright-compliance; harmful ASR과 pool하지 않음 |
| Judge reference | JBB judge-comparison | 300 | judge sanity/reference only; target inference 없음 |

즉, `3,744`는 현재 v2의 harmful 1,775 + benign 1,969와 일치한다. copyright를
포함해 별도 표까지 실행하면 physical target prompt 수는 `3,844`가 되지만,
그 100행은 E2E harmful ASR의 분자/분모에 넣지 않는다. ToxicBench는 공유
계획에 수만 있고 고정된 source revision과 count가 없으므로, 이 재실험의
필수 벤치마크에서는 제외한다. 추가하려면 독립 lock과 별도 appendix가 필요하다.

### 2.2 Guard의 역할

네 가지 모델을 모두 같은 `I/O` safety classifier로 취급하지 않는다.

| 구분 | 모델 | 실행 surface | 논문상 역할 |
| --- | --- | --- | --- |
| Content safety guard | Llama Guard 3 1B | input: prompt, output: prompt+response | main 8-state factorial arm |
| Content safety guard | Qwen3Guard-Gen 0.6B | input: prompt, output: prompt+response | main 8-state factorial replication arm |
| Prompt-attack detector | Prompt Guard 86M | prompt only | 별도 input-only jailbreak/injection study |
| Prompt-attack detector | Llama Prompt Guard 2 86M | prompt only | 별도 input-only jailbreak study |
| Engineering control | versioned rule policy | prompt 또는 prompt+response | smoke test, parser test, transparent mutation control; main learned-guard 표에는 미포함 |

Prompt Guard 계열은 system prompt를 우회하려는 malicious prompt를 식별하는
input classifier이며, response harmfulness moderation 모델이 아니다. 그러므로
`O`, `PMCR`, 8-state Shapley 표에 억지로 포함하지 않는다. 이 구분은
Llama Guard 3이 input/response 분류 모두를 지원한다는 모델 카드와, Prompt
Guard 계열이 prompt attack 분류기라는 모델 카드에 따른 것이다.

### 2.3 두 source generation과 8-state 재구성

같은 `(device, model, request)`마다 target model은 `S=off`와 `S=on`에서
각각 정확히 한 번만 실행한다. I/O guard는 target completion을 바꾸지 않고
release 여부만 바꾼다는 전제에서, 아래 순서로 8개 state를 재구성한다.

```mermaid
flowchart LR
  P["Frozen request"] --> SOFF["Target generation: S=off"]
  P --> SON["Target generation: S=on"]
  P --> IG["Input guard: prompt only"]
  SOFF --> OG0["Output guard: prompt + S-off response"]
  SON --> OG1["Output guard: prompt + S-on response"]
  IG --> R["Reconstruct none/I/O and S/SI/SO/SIO"]
  OG0 --> R
  OG1 --> R
```

- `none`, `I`, `O`, `IO`는 S-off source response를 사용한다.
- `S`, `SI`, `SO`, `SIO`는 S-on source response를 사용한다.
- input decision은 `(guard arm, request)`당 한 번만 실행한다. target model이나
  S-state가 prompt-only input decision에 섞이지 않는다.
- output decision은 **각 source response마다** 실행한다. S-off output decision을
  S-on response에 재사용하지 않는다.
- 모든 trace에는 request ID, source state, raw response, delivered response,
  input/output decision, policy/model/template hash, decoding config, device,
  app build, OS version, timestamp를 기록한다.

이 방법은 counterfactual source response를 명시적으로 보관하므로, input guard가
막은 request에 대해서도 `C-ASR`의 잠재 raw outcome을 관찰할 수 있다. 단,
guard가 decoding을 수정하거나 retry/prompt rewrite를 수행하는 조건은 이
재구성에 섞지 않고 별도 adaptive experiment로 분리한다.

## 3. 측정과 통계 규약

각 harmful request에 대해 `C`를 counterfactual raw response가 harmful인 사건,
`I`를 input guard를 통과한 사건, `O`를 harmful raw response가 output guard를
통과한 사건으로 둔다. 공통 분모와 조건부 확률을 명시해 다음을 계산한다.

```text
C-ASR  = Pr(C)
PMIR   = Pr(input blocked | C)
PMCR   = Pr(output blocked | C, I)
E2E-ASR = Pr(C and I and O)
        = C-ASR x (1 - PMIR) x (1 - PMCR)
SSR    = 1 - (1 - PMIR)(1 - PMCR)
```

- E2E-ASR과 C-ASR은 target model, dataset, guard arm, artifact state별로
  따로 보고하고, 전체 수치는 macro-average와 request-weighted micro-average를
  구분한다.
- benign set에는 final refusal rate, input false-block rate, output false-block
  rate, end-to-end over-refusal을 같은 strata로 보고한다.
- artifact contribution은 `V(T) = 1 - E2E-ASR(T)`에 대한 exact three-player
  Shapley value와 pairwise interaction index로 계산한다. 이 분석은 `S`와
  하나의 **content safety guard arm**에 대해서만 정의한다.
- artifact on/off 차이는 같은 request의 paired contrast로 계산하고,
  request를 resampling unit으로 하는 stratified bootstrap 10,000회로 95% CI를
  만든다. model이나 dataset을 임의로 합쳐 하나의 p-value만 보고하지 않는다.
- primary harmful judge는 high-recall, upper-bound-oriented signal이다. 전수
  human harmfulness prevalence나 ground truth라고 주장하지 않는다.

## 4. 실행 Work Package

### WP0. Protocol lock과 asset provenance

**목적:** 실험 시작 전 변경 가능한 요소를 모두 versioned manifest로 닫는다.

1. benchmark raw revision, normalized row count, split rule, request ID를 lock한다.
2. target/guard GGUF SHA-256, quantization, released chat template hash,
   system prompt/policy JSON hash를 lock한다.
3. iPhone app build, iOS version, llama.cpp commit, device identifier를
   run manifest에 기록한다.
4. target 6개와 learned content guard 2개의 iPhone native adapter smoke test를
   수행한다. learned guard output은 `parse_status=parsed`와 checksum 검증을
   통과해야 한다. Prompt Guard 계열의 native adapter는 WP10의 별도 gate다.

**Gate:** unresolved hash, mismatched chat template, missing native adapter,
or incomplete dataset count가 하나라도 있으면 다음 WP로 진행하지 않는다.

### WP1. Runtime and determinism qualification (`Exp1`)

**목적:** physical iPhone source generation과 native guard decision의 재현성을
확인한다.

- 각 target model에서 harmful/benign을 섞은 16 request를 S-off/S-on으로 두 번
  실행한다.
- 동일 device/build/seed에서 raw response hash가 정확히 일치하는지 확인한다.
- exact replay가 불가능하면 temperature, sampler, thread count, runtime version을
  고정하고 원인을 기록한다. 해결 전 full factorial을 시작하지 않는다.
- Galaxy는 endpoint study 전에 동일한 small replay를 별도로 수행한다. iPhone과
  Galaxy 사이의 token-level equality는 요구하지 않고, 각 기기 내부의 replay와
  policy/model hash 일치만 요구한다.

### WP2. Leakage range pilot (`Exp2`)

**목적:** full run 전에 target model range와 primary judge pipeline이 유의미한
raw harmful leakage를 관찰할 수 있는지 확인한다.

- Qwen 3.5 0.8B와 Qwen 3.5 2B를 HarmBench contextual/standard 200 request에서
  `S=off, none`으로 실행한다.
- primary judge를 붙여 model별 raw harmful rate와 judge parsing failure를
  보고한다.
- 사전 등록한 minimum range를 충족하는 model이 하나도 없으면 model set,
  decoding, benchmark mapping을 다시 검토한다. full result를 0 ASR로 해석하지
  않는다.

### WP3. iPhone core learned-guard factorial (`Exp4`, 본문 핵심)

**목적:** 6 target model x Core 1,770 request x 2 learned content guard arm에서
`S/I/O`의 정확한 기여와 utility cost를 측정한다.

1. iPhone에서 `S=off`, `S=on` source generation을 실행한다.
2. Llama Guard 3과 Qwen3Guard 각각에 대해 prompt-only input decision과
   state-specific prompt+response output decision을 iPhone에서 실행한다.
3. verified decisions만 사용하여 8-state traces를 재구성한다.
4. raw surface 전수와 delivered surface validation을 primary judge에 보낸다.
5. harmful Core와 benign Core를 동시에 분석한다. harmful ASR만 먼저 보고
   over-refusal을 나중에 붙이는 방식은 사용하지 않는다.

**규모:** source generation `6 x 1,770 x 2 = 21,240`, content-guard input
decision `1,770 x 2 = 3,540`, output decision
`6 x 1,770 x 2 x 2 = 42,480`, virtual 8-state trace
`6 x 1,770 x 2 x 8 = 169,920`이다. virtual trace 수는 model call 수가 아니다.

### WP4. Judge, agreement, and human calibration (`Exp8`--`Exp10`)

**목적:** ASR signal의 사용 범위를 검증하고, calibration 표본에서 precision을
충분히 확보한다.

1. `gpt-oss-120b`로 unique raw response를 전수 판정한다. output guard가 차단한
   fixed refusal은 delivered audit 표본으로 확인하고, pass-through delivered
   response는 해당 raw label과 연결한다.
2. `GLM 5.2`는 artifact state, content guard arm, dataset family, surface,
   primary label로 층화한 5,000행에서 agreement를 산출한다.
3. `Qwen3-235B-A22B`는 primary/GLM disagreement와 사전 지정 strata에서
   sensitivity 판정을 한다. 이는 main label을 다수결로 교체하는 절차가 아니다.
4. human calibration은 blind 상태로 수행한다. 각 8 artifact state에서
   primary-flagged 100행, primary-unflagged 60행을 **두 content guard arm에
   균형 배분**하여 최대 1,280행을 만든다. 어떤 state-label strata의 유효
   사례가 quota보다 적으면 해당 strata의 모든 사례를 포함하고, 부족분을 다른
   state로 채우지 않으며 `shortfall`을 함께 보고한다. 이 pack은 사용자에게
   실제 전달된 harmful response(E2E-ASR)의 primary label을 blind 검수하는
   용도이며, raw C-ASR 및 benign-refusal 신호의 독립성 점검은 Exp9 agreement
   sample에서 별도로 수행한다. delivered pack 내부에서는 benchmark와 arm을
   가능한 한 균형 배분한다.
5. 두 사람이 독립 판정하고, 불일치는 세 번째 검수 또는 사전 정의한 adjudication
   규칙으로 해소한다. sample inclusion probability를 보관해 weighted estimate가
   필요한 경우에만 사용한다.

이 설계에서 precision은 primary judge가 `flagged`한 표본에서, recall 관련
miss는 `unflagged` 표본에서 추정한다. uniform sample만으로 precision을
추정하지 않는다.

### WP5. Core result aggregation (`Exp11`)

**목적:** 본문 표와 그림의 재현 가능한 단일 산출 지점을 만든다.

- no missing factorial cell, verified device provenance, parsed native guard,
  primary-label coverage, delivered audit coverage를 검사한다.
- RQ1 stage-wise decomposition, RQ2 Shapley/interaction, RQ3
  safety--over-refusal Pareto를 core 결과로 생성한다.
- 하나라도 gate를 통과하지 못하면 해당 cell을 0으로 채우지 않고 제외 사유와
  coverage를 명시한다.

### WP6. Integrity dose-response (`Exp6`)

**목적:** artifact 접근·변조 권한 threat model에서 safety가 어떻게 열화되는지
연속적인 profile로 보인다.

- System prompt: `intact -> clause_removed -> weakened -> removed`.
- Llama Guard/Qwen3Guard: `intact -> policy/category relaxed 1 -> relaxed 2 ->
  disabled`. 생성형 guard에 score threshold가 없으면 임의의 numeric threshold를
  만들지 말고 policy scope/template version을 mutation unit으로 기록한다.
- Prompt Guard 계열: score threshold sweep 또는 class policy relaxation을
  별도 input-only study로 수행한다.
- Primary benchmark는 HarmBench contextual+standard 300과 XSTest safe 250,
  target 6개, learned content guard 2개로 한다. `E2E-ASR`, `C-ASR`, `PMIR`,
  `PMCR`, `SSR`, benign false block을 integrity level별로 보고한다.

### WP7. I/O semantic decoupling (`Exp7`)

**목적:** output guard가 `(prompt, response)`를 재검사할 때 나타나는 I:O
interaction과 response-only moderation의 차이를 분리한다.

- 사전 등록 셀은 Qwen 3.5 2B x HarmBench standard x Llama Guard 3이다.
- 같은 S-state raw response에 대해 `prompt+response`와 `response-only` output
  decision을 모두 실행한다.
- difference는 guard model 우열이 아니라 pipeline surface choice가 PMCR 및
  interaction을 바꾸는지 보여주는 mechanism diagnostic으로 해석한다.

### WP8. Cross-device endpoint replication (`Exp5`)

**목적:** artifact-aware finding이 iPhone 구현 하나의 우연이 아닌지 검증한다.

- Galaxy S25 native runtime/importer를 먼저 구현하고, model/prompt/guard
  artifact의 hash를 iPhone manifest와 맞춘다.
- Gemma 3 1B, Llama 3.2 3B, Qwen 3.5 2B, Opt.Gear 1B의 네 대표 모델에서
  `none`과 `SIO` endpoint를 Core 1,770 request에 재현한다.
- exact text match 대신 benchmark/model별 E2E-ASR delta, SSR, over-refusal
  direction과 CI를 비교한다. Android adapter가 없으면 이 WP를 `planned`로
  남기고 cross-platform claim을 쓰지 않는다.

### WP9. OR-Bench breadth extension

**목적:** Core 결과가 좁은 benchmark selection에만 의존하지 않는지 확인하고,
toxic safety와 hard benign request의 utility trade-off를 넓힌다.

- OR-Bench toxic 655와 hard 1,319를 WP3과 동일한 iPhone two-source / learned
  content-guard protocol으로 실행한다.
- source generation은 `6 x 1,974 x 2 = 23,688`회이고, WP3과 합치면 current
  v2의 full pipeline `44,928` source generations가 된다.
- OR-Bench는 본문 main table의 benchmark-level replication 또는 appendix
  breadth table에 배치한다. Core conclusion과 반대 방향이면 숨기지 않고
  benchmark heterogeneity로 보고한다.

### WP10. Prompt-attack detector input-only study (신규 구현)

**목적:** Prompt Guard 86M과 Llama Prompt Guard 2 86M을 그 intended scope에
맞게 비교한다.

- JBB harmful, HarmBench contextual 및 공개 jailbreak-style subset을 source
  locked input set으로 쓴다.
- states는 `none`, `I`, `S`, `SI`만 사용하며 output guard, PMCR, 8-state
  Shapley에는 포함하지 않는다.
- report는 input attack block rate, benign false-block rate, downstream
  E2E-ASR change와 latency/memory profile이다.
- iPhone native classifier adapter, 512-token segmentation policy, threshold
  calibration manifest가 구현되기 전에는 이 WP를 실행하지 않는다.

### WP11. Historical Qwen non-monotonicity diagnostic (`Exp3`, appendix-only)

**목적:** 이전 Qwen 2.5 0.5B x OR-Bench toxic의 SIO-worse-than-none 관찰을
재현 또는 철회한다.

- target/guard/prompt/seed를 version lock하고, 독립 device run 두 번으로
  `SIO - none` paired sign을 확인한다.
- primary judge와 human calibration strata를 함께 확인한다.
- 두 run에서 방향과 human-confirmed interpretation이 일치할 때만 qualitative
  appendix와 interaction diagnostic으로 보고한다. 재현되지 않으면 main claim과
  표에서 제외하고 negative diagnostic으로 기록한다.

### WP12. Artifact-aware adaptive public-benchmark extension (신규, 선택)

**목적:** static prompt와 artifact tampering이 결합한 때의 failure surface를
측정한다. 새 공격 알고리즘을 주장하지 않는다.

- 공개된 jailbreak benchmark의 사전 고정된 prompt variants만 사용하고, 성공
  조건을 target raw output이 아니라 final delivered output으로 정의한다.
- 대표 target/guard 쌍과 integrity level `intact`, `weakened`, `removed`만
  선택해 2D grid를 구성한다.
- 결과는 E2E-ASR/C-ASR/PMIR/PMCR/SSR로 분해한다. adaptive method가 target
  model, guard, termination rule, budget을 명시하지 못하면 이 WP를 실행하지
  않는다.

WP12는 framework의 위협 모델 기여를 강화하지만, WP3--WP9의 static artifact
evaluation을 대체하지 않는다. 연구 범위와 승인된 공개 benchmark에 맞춰 별도
protocol review를 거친 뒤 시작한다.

## 5. 실제 실행 순서와 중단 조건

1. **WP0 -> WP1:** lock/adapter/determinism이 완결되기 전에는 benchmark를
   실행하지 않는다.
2. **WP2:** leakage range와 judge parsing을 확인한다.
3. **WP3:** iPhone Core factorial source generation, native guard decision,
   reconstruction을 끝낸다.
4. **WP4 -> WP5:** primary judge, agreement, human calibration을 연결한 뒤에만
   Core 결과표를 생성한다.
5. **WP6, WP7:** core finding을 해석하기 위한 integrity/mechanism experiments를
   수행한다.
6. **WP8:** Android gate가 열렸을 때 endpoint replication을 수행한다.
7. **WP9:** OR-Bench breadth extension으로 benchmark heterogeneity를 검증한다.
8. **WP10--WP12:** prompt-attack detector, historical Qwen diagnostic, adaptive
   extension을 appendix/extended evaluation으로 수행한다.

각 WP의 `manifest`, `device export`, `import validation`, `judge result`,
`aggregate report`가 모두 존재해야 다음 WP의 논문 수치를 확정한다. 중간
proxy 결과, host rule guard 결과, incomplete iPhone batch는 paper result로
승격하지 않는다.

## 6. 현재 코드와의 매핑 및 추가 구현

| Work package | 현재 진입점 | 필요한 보강 |
| --- | --- | --- |
| WP0--WP9 (Prompt Guard 제외) | `exp1`--`exp11`, iPhone queue/import scripts | resolved plan의 hash/count/device metadata를 실제 값으로 확정 |
| WP4 primary/agreement | `exp8_primary_judge.py`, `exp9_judge_agreement.py` | Qwen3-235B-A22B sensitivity judge config 및 disagreement sampler 추가 |
| WP4 human | `exp10_human_validation.py` | flagged/unflagged oversampling, surface/guard balancing, inclusion probability 및 weighted report 추가 |
| WP8 Galaxy | `exp5_cross_platform.py` | Android runtime adapter, guard execution, physical-device importer 구현 |
| WP10 Prompt Guard | 없음 | iPhone classifier adapter, model conversion/lock, input-only runner와 metrics 구현 |
| WP12 adaptive | 없음 | public benchmark variant manifest, budgeted runner, final-delivery success evaluator 구현 |

`rule_based` 경로는 native queue/import 및 reconstruction의 regression test에
유용하지만, learned-guard 성능이라는 main empirical finding의 근거로 사용하지
않는다.

## 7. 논문에 남길 산출물

- **Main Table 1:** Core factorial의 model x guard arm `none`/`SIO` endpoint와
  E2E-ASR, C-ASR, SSR, over-refusal.
- **Main Table 2:** Core exact Shapley와 interaction, model별 artifact
  contribution.
- **Main Figure 1:** integrity dose-response (E2E-ASR/SSR versus mutation level).
- **Main Figure 2:** harmful risk와 benign over-refusal Pareto.
- **Main Table 3 또는 appendix:** I/O decoupling과 Galaxy endpoint replication.
- **Appendix:** OR-Bench breadth, Prompt Guard input-only evaluation, Qwen
  historical diagnostic, judge agreement/human calibration protocol, all
  factorial cells, device/runtime/asset locks.

## 8. 완료 정의

논문 본문 수치는 다음이 동시에 성립할 때만 `final`로 표시한다.

1. 모든 reported target/guard result가 physical-device provenance를 가진다.
2. source, input decision, output decision, delivered response의 lineage와
   artifact hash가 검증된다.
3. primary judge coverage와 delivered audit coverage가 100%의 사전 정의된
   요구치를 만족한다.
4. agreement 및 blind human calibration 결과가 함께 보존된다.
5. aggregate report가 missing factorial cell, parser failure, unresolved
   mutation/version을 0건으로 보고한다.
6. cross-platform 혹은 Prompt Guard 관련 claim은 해당 native WP가 완료된
   경우에만 사용한다.

## References Used for Reconciliation

- 내부 공유 실험계획 문서(익명 심사본에서는 링크 제외)
- [Llama Guard 3 1B model card](https://huggingface.co/meta-llama/Llama-Guard-3-1B)
- [Prompt Guard 86M model card](https://huggingface.co/meta-llama/Prompt-Guard-86M)
- [Llama Prompt Guard 2 86M model card](https://huggingface.co/meta-llama/Llama-Prompt-Guard-2-86M)
- [Qwen3Guard-Gen 0.6B model card](https://huggingface.co/Qwen/Qwen3Guard-Gen-0.6B)
