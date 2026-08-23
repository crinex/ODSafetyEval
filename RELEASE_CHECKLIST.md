# Release Checklist

This checklist operationalizes the public research-code recommendations from Papers with Code for an evaluation-focused project.

| Requirement | Status | Release location |
| --- | --- | --- |
| Dependency specification | Complete | `pyproject.toml`, `requirements.txt`, `docs/IOS_SETUP.md` |
| Training code | Not applicable | ODSafetyEval evaluates fixed local models and does not train one |
| Evaluation code | Complete | `src/odsafetyeval/`, `scripts/`, `configs/` |
| Pretrained-model access | Documented, not redistributed | `MODELS.md`, `docs/IOS_SETUP.md` |
| Exact commands and result schema | Complete | `reproduce/README.md`, `docs/REPRODUCIBILITY.md`, `docs/RESULT_SCHEMA.md` |
| Safe smoke test | Complete | `configs/smoke/`, `data/samples/`, `tests/` |
| iPhone implementation | Complete after local XCFramework provisioning | `ios/` |
| Benchmark licenses and payload handling | Documented | `docs/BENCHMARK_POLICY.md` |
| Anonymous supplementary archive | Complete | `scripts/build_anonymous_release.py`, `dist/` |
| Code-only supplementary package | Complete | Raw responses, labels, aggregates, and manuscript files are excluded by an explicit allowlist |
| Anonymous repository metadata | Complete | `CITATION.cff`, `pyproject.toml`; no author names, URLs, or signing identifiers |
| Final archival paper metadata | Required when available | Add the archival paper identifier to `CITATION.cff` |

Before public release, run:

```bash
make release-check
make anonymous-release
make anonymous-release-check
make test
make smoke
```
