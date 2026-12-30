PYTHON ?= python3

.PHONY: test dry-run analyze-smoke ppi-demo

test:
	$(PYTHON) -m unittest discover -s tests -v

dry-run:
	$(PYTHON) scripts/run_single_task.py \
		--instance-id cyclotruc__gitingest-94 \
		--config configs/example_config.yaml \
		--out-dir /tmp/aer-dry-run \
		--full-repo-tests \
		--run-judge \
		--dry-run

analyze-smoke:
	$(PYTHON) scripts/analyze_results.py \
		--runs-dir data/smoke-2026-12/sanitized_4x3

ppi-demo:
	$(PYTHON) scripts/analyze_results.py --demo-ppi
