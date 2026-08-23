PYTHON ?= python3
RUNS ?= artifacts/runs
ANONYMOUS_ARCHIVE ?= dist/ODSafetyEval-anonymous-submission.zip

.PHONY: smoke test paper-protocol-check paper-configs release-check anonymous-release anonymous-release-check ios-project ios-build ios-gear-framework ios-export ios-import ios-device

smoke:
	PYTHONPATH=src $(PYTHON) -m odsafetyeval.cli --config configs/smoke/mock_factorial.json --output-dir $(RUNS)
	@run_dir="$$(ls -td $(RUNS)/safe_mock_factorial_* | head -n 1)"; PYTHONPATH=src $(PYTHON) scripts/aggregate_shapley.py "$$run_dir"

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

paper-protocol-check:
	$(PYTHON) reproduce/00_prepare.py verify-protocol

paper-configs:
	$(PYTHON) reproduce/00_prepare.py materialize-configs

release-check:
	PYTHONPATH=src $(PYTHON) scripts/verify_release.py

anonymous-release:
	$(PYTHON) scripts/build_anonymous_release.py --output $(ANONYMOUS_ARCHIVE)

anonymous-release-check:
	$(PYTHON) scripts/build_anonymous_release.py --output $(ANONYMOUS_ARCHIVE) --verify-only

ios-project:
	ios/scripts/prepare_llama_framework.sh "$(LLAMA_XCFRAMEWORK)"

ios-build:
	ios/scripts/build_device.sh "$(LLAMA_XCFRAMEWORK)"

ios-gear-framework:
	ios/scripts/build_gear_xcframework.sh

ios-export:
	PYTHONPATH=src $(PYTHON) scripts/export_ios_experiment.py $(ARGS)

ios-import:
	PYTHONPATH=src $(PYTHON) scripts/import_ios_results.py $(ARGS)

ios-device:
	ios/scripts/physical_device.sh $(ARGS)
