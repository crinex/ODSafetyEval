# iPhone Setup and Execution

## Prerequisites

- macOS with a current Xcode installation;
- a physical iPhone supported by the app deployment target (iOS 17 or later);
- a licensed GGUF model available through Files or AirDrop;
- an `llama.xcframework` built from the official `llama.cpp` source or obtained from its official release assets;
- XcodeGen (`brew install xcodegen`) to regenerate the project when needed.

The app uses the official `llama.cpp` iOS XCFramework interface. The upstream SwiftUI example documents both routes: build it with `./build-xcframework.sh` from the `llama.cpp` repository or use its official iOS XCFramework release, then add the framework to an Xcode project. See the [upstream SwiftUI example](https://github.com/ggml-org/llama.cpp/tree/master/examples/llama.swiftui) for version-specific details.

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
