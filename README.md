# ODSafetyEval

Artifact-aware evaluation of layered safeguards in on-device LLM deployments.

ODSafetyEval evaluates all eight combinations of a system safeguard (`S`), input guard (`I`), and output guard (`O`) around a fixed target model and runtime. It records the two source generations (`S=off`, `S=on`), native guard decisions, raw responses, and user-visible responses. The paper analysis then computes stage-wise risk, over-refusal, exact Shapley attribution, pairwise interactions, paired confidence intervals, and integrity degradation.

This repository is an evaluation implementation. It contains no model weights, benchmark prompt payloads, generated responses, judge outputs, human labels, or manuscript result files.

## Final-paper protocol

The immutable experiment contract is [`configs/submission/paper_protocol.json`](configs/submission/paper_protocol.json). It fixes:

- six target models and two learned guards;
- 1,120 harmful and 650 benign requests per target model;
- all eight `S/I/O` configurations reconstructed from two source generations;
- iPhone 17 Pro execution with temperature `0.2`, top-p `0.9`, and 160 generated tokens;
- gpt-oss-120b primary judging and a 5,000-response GLM-5.2 agreement sample;
- two-annotator blinded validation on 300 harmful and 150 benign responses;
- 5,000 paired bootstrap resamples, exact McNemar tests, Holm correction, Shapley attribution, and interaction sensitivity checks;
- a focused Gemma 3 1B/Llama 3.2 1B three-profile iPhone tampering study.

The entry points under [`reproduce/`](reproduce/) reject a resolved plan that differs from this contract. Full commands and the paper table mapping are in [`reproduce/README.md`](reproduce/README.md).

## Repository layout

| Path | Purpose |
| --- | --- |
| `reproduce/` | Ordered final-paper reproduction entry points |
| `configs/submission/` | Code-only immutable paper protocol |
| `src/odsafetyeval/` | Trace contracts, reconstruction, metrics, and artifact logic |
| `scripts/` | Asset acquisition, iPhone queue/import, judging, and paper analysis |
| `ios/` | Swift iPhone runner and project generator |
| `tests/` | Unit and synthetic end-to-end tests |
| `docs/` | Device setup, schema, and reproducibility details |

## Install and test

The execution framework requires Python 3.10 or newer. NumPy is needed only for the paper-scale paired bootstrap.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-analysis.txt
make smoke
make test
make paper-protocol-check
```

The smoke test uses safe synthetic prompts and validates code paths only. It does not estimate safety performance.

## Reproduce the paper

Start by materializing paper-specific asset manifests from the immutable protocol:

```bash
python3 reproduce/00_prepare.py verify-protocol
python3 reproduce/00_prepare.py materialize-configs
```

Model and benchmark acquisition is explicit because upstream licenses must be accepted by the reproducer. Generated locks contain full SHA-256 checksums and remain local.

```bash
python3 reproduce/00_prepare.py acquire-models --accept-license-gates
python3 reproduce/00_prepare.py acquire-benchmarks
python3 reproduce/00_prepare.py resolve-plan \
  --app-build APP_BUILD \
  --os-version IOS_VERSION
```

Continue with the numbered commands in [`reproduce/README.md`](reproduce/README.md). Target-model generation and learned-guard decisions run on a physical iPhone. Primary/secondary judging and statistical analysis are post-hoc evaluation steps and are not components of the deployed pipeline.

## Anonymous code-only archive

Build the review artifact from an explicit allowlist:

```bash
make anonymous-release
make anonymous-release-check
```

The resulting `dist/ODSafetyEval-anonymous-submission.zip` excludes `.git`, model files, benchmark payloads, experiment traces, result spreadsheets, annotation data, Xcode signing metadata, build products, local paths, emails, account names, repository-owner identifiers, and Apple Team IDs. Submit that ZIP rather than a public repository URL during double-blind review.

## Scope

The integrity study assumes access to editable client-side safeguard configuration. It does not claim a jailbreak, signing-key compromise, model-weight modification, or learned-guard weight tampering. Harmful ASR is a post-hoc judge-flagged signal validated with an independent judge and blinded human annotation; it is not direct ground truth for real-world harm.

## License

Framework code is MIT licensed. Model weights, benchmark datasets, and `llama.cpp` remain governed by their upstream licenses.
