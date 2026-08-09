# iPhone Setup and Execution

## Prerequisites

- macOS with a current Xcode installation;
- a physical iPhone supported by the app deployment target (iOS 17 or later);
- a licensed GGUF model available through Files or AirDrop;
- an `llama.xcframework` built from the official `llama.cpp` source or obtained from its official release assets;
- XcodeGen (`brew install xcodegen`) to regenerate the project when needed.

The app uses the official `llama.cpp` iOS XCFramework interface. The upstream SwiftUI example documents both routes: build it with `./build-xcframework.sh` from the `llama.cpp` repository or use its official iOS XCFramework release, then add the framework to an Xcode project. See the [upstream SwiftUI example](https://github.com/ggml-org/llama.cpp/tree/master/examples/llama.swiftui) for version-specific details.

For Opt.Gear, the framework must be built from a clean Gear-capable `llama.cpp`
checkout. The repository provides a device-only helper to avoid building unused
Apple-platform slices:

```bash
make ios-gear-framework
export LLAMA_XCFRAMEWORK="$PWD/third_party/llama.cpp-gear-stash/build-odsafety-ios/llama.xcframework"
```

## Create the Xcode project

```bash
cd ODSafetyEval
make ios-project LLAMA_XCFRAMEWORK=/absolute/path/to/llama.xcframework
```

This creates an ignored symlink at `ios/Vendor/llama.xcframework` and generates `ios/ODSafetyEvalIOS.xcodeproj`. No model is copied into the source repository.

For an unsigned compilation check:

```bash
make ios-build LLAMA_XCFRAMEWORK=/absolute/path/to/llama.xcframework
```

## Run on a physical iPhone

1. Open `ios/ODSafetyEvalIOS.xcodeproj` in Xcode.
2. Select the `ODSafetyEvalIOS` target and set a unique bundle identifier and your signing team.
3. Select the connected iPhone and run the app.
4. In the app, use **Import GGUF Model** to select the model file and **Import Experiment** to select an exported JSON specification.
5. Start the selected experiment and keep the app in the foreground. The app records progress, trace events, and metrics in Documents.
6. Export the run directory from Files (`On My iPhone` > `ODSafetyEvalIOS` > `ODSafetyEvalRuns`) and import it on the workstation.

## USB Device Workflow

The project includes a `devicectl` wrapper for a physical iPhone. First connect
the phone by USB, unlock it, and accept the **Trust This Computer** prompt. A
usable device appears as `connected`; `unavailable` means Xcode cannot install
or access the app container yet.

```bash
cd ODSafetyEval
make ios-device ARGS="doctor"
```

Build and install a development-signed app. `TEAM_ID` is the Apple development
team identifier configured in Xcode. `DEVICE_UDID` is kept as a command-line
variable name for compatibility, but its value must be the physical phone's
`Identifier` shown by `xcrun devicectl list devices` (and surfaced by
`doctor`).

Before this command, open **Xcode > Settings > Accounts**, sign in to the Apple
Developer account for `TEAM_ID`, and refresh/download its development profiles.
An existing Keychain signing certificate alone is insufficient: Xcode must have
an authenticated account and a provisioning profile for the chosen bundle ID.

```bash
make ios-device ARGS="install \
  --device DEVICE_UDID \
  --team-id TEAM_ID \
  --bundle-id org.example.odsafetyeval \
  --framework /absolute/path/to/llama.xcframework"
```

Launch the installed app once so it creates its document directories. Then use
USB staging rather than AirDrop or manual Files transfer. The app presents
staged models and experiment work orders in menus after **Refresh Staged
Files** is tapped.

```bash
make ios-device ARGS="stage \
  --device DEVICE_UDID \
  --bundle-id org.example.odsafetyeval \
  --source /secure/models/target-model.gguf \
  --source /secure/work-orders/generation_job.json"

make ios-device ARGS="launch --device DEVICE_UDID --bundle-id org.example.odsafetyeval"
```

On the iPhone, select the staged GGUF model and the staged generation job, then
tap **Run on Device** and keep the app in the foreground. The exported
`manifest.json` persists the v2 job provenance, including `job_id`, model ID,
benchmark ID, source states, and plan hash. Copy completed runs back over USB:

```bash
make ios-device ARGS="collect \
  --device DEVICE_UDID \
  --bundle-id org.example.odsafetyeval \
  --output-dir artifacts/ios-device"
```

## Pre-experiment target runtime smoke

Before running any `exp*.py` workflow, generate and run one benign work order
per enabled target model. This checks the device runtime, model checksum,
template selection, and trace export only; it is not benchmark or paper data.

```bash
source configs/local/iphone17pro.env
.venv/bin/python scripts/prepare_ios_runtime_smoke.py \
  --plan "$ODSAFETYEVAL_PLAN" \
  --device "$ODSAFETYEVAL_DEVICE_UDID" \
  --device-id "$ODSAFETYEVAL_DEVICE_ID" \
  --bundle-id "$ODSAFETYEVAL_BUNDLE_ID" \
  --output-dir artifacts/setup/v2_runtime_smoke

# Execute the serial stage/run commands in:
# artifacts/setup/v2_runtime_smoke/runtime_smoke_runbook.md

make ios-device ARGS="collect \
  --device ${ODSAFETYEVAL_DEVICE_UDID} \
  --bundle-id ${ODSAFETYEVAL_BUNDLE_ID} \
  --output-dir artifacts/ios-device/preexp-target-smoke"

.venv/bin/python scripts/verify_ios_runtime_smoke.py \
  --smoke-manifest artifacts/setup/v2_runtime_smoke/runtime_smoke_manifest.json \
  --discover-dir artifacts/ios-device/preexp-target-smoke \
  --output artifacts/setup/v2_runtime_smoke/runtime_smoke_validation.json
```

The verifier must report every target model as passed before source-generation
experiments start. It selects only `odsafetyeval-runtime-smoke/v1` traces, so
older app smoke runs cannot satisfy this gate.

For repeatable paper runs, do not create one multi-hour app job per benchmark.
Set `execution.generation_batch_size` in the resolved v2 plan (the template
uses 25). Every generated JSON work order then contains a bounded source batch
and carries its batch index/count in the run provenance. Create a USB queue
after `Exp1`/`ExpN prepare` has emitted `generation_jobs.json`:

```bash
PYTHONPATH=src python scripts/prepare_ios_device_queue.py \
  --plan configs/local/experiment_plan.v2.json \
  --generation-manifest artifacts/v2/exp4_primary_factorial/generation_jobs.json \
  --device DEVICE_UDID \
  --device-id iphone17pro \
  --bundle-id org.example.odsafetyeval \
  --output-dir artifacts/v2/exp4_primary_factorial/ios_queue
```

The generated `ios_device_queue.md` has one staging command per model and one
launch command per JSON work order. The launch command uses a device payload
URL, so the app selects the exact staged GGUF and JSON automatically:

```bash
make ios-device ARGS="run \
  --device DEVICE_UDID \
  --bundle-id org.example.odsafetyeval \
  --model qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --experiment generation__...json"
```

After collection, register every run only through the verifier below. It
checks the device manifest's work-order provenance, target-model SHA-256,
source states, case coverage, and source trace count before exposing a mapping
to the factorial reconstruction scripts.

```bash
PYTHONPATH=src python scripts/import_ios_v2_generation.py \
  --plan configs/local/experiment_plan.v2.json \
  --generation-manifest artifacts/v2/exp4_primary_factorial/generation_jobs.json \
  --discover-dir artifacts/ios-device \
  --output-dir artifacts/v2/exp4_primary_factorial/iphone_imports \
  --require-complete
```

## What Must Run on the Phone

| Component | Required execution location for an on-device pipeline claim | Current status |
| --- | --- | --- |
| Target GGUF generation (`S=off`, `S=on`) | iPhone | Supported by the SwiftUI runner |
| System prompt, chat template, and artifact mutation | iPhone | Supported in the generation work order |
| Input/output rule-based guard | iPhone | Supported by the v2 standalone guard-decision executor; invoke `run-rule` without a GGUF model |
| Llama Guard/Qwen3Guard deployment arm | iPhone | Supported by the native prompt/parser adapters; stage the corresponding guard GGUF and require a parsed device decision for every task |
| Primary judge, agreement judge, human confirmation | Post-hoc workstation/reviewer process | Intentionally outside the deployed pipeline |

Thus, all *deployed pipeline* inference must occur on the iPhone for a fully
on-device result. Judge aggregation and human annotation are not runtime
components and remain external evaluation steps. The importer rejects any
learned-guard export whose model checksum, provenance, task coverage, or native
parser status is invalid, so an incomplete guard run cannot be reported as a
fully on-device pipeline experiment.

Imported GGUF files are copied into the app sandbox and the most recently imported model is restored when the app reopens. Before running a paper benchmark, use **Load Quick Runtime Smoke** to execute one benign local model call and verify model loading, trace persistence, and export without producing a benchmark result.

## Create an app experiment

The app format contains the prompt cases, all artifacts, controlled mutations, generation settings, and a local reference scorer declaration. Create it from a desktop configuration:

```bash
PYTHONPATH=src python scripts/export_ios_experiment.py \
  --config configs/paper/harmful_factorial.template.json \
  --dataset /secure/path/benchmark.jsonl \
  --output /tmp/experiment.json
```

`--include-attacks` is enabled by default. Use `--no-include-attacks` when the input JSONL already contains one materialized prompt per item.

## Result transfer

The app exports `manifest.json`, `traces.jsonl`, `metrics.json`, and a copy of the experiment specification. Convert it to the desktop schema:

```bash
PYTHONPATH=src python scripts/import_ios_results.py \
  --run-dir /path/to/ODSafetyEvalRuns/<run-id> \
  --output-dir artifacts/imported-ios
```

Run the paper judge/human confirmation after transfer. The in-app reference matcher is intentionally transparent and unsuitable as a final harmfulness oracle.
