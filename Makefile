VENV_BIN ?= .venv/bin

.PHONY: doctor test reproduce-debug reproduce-results reproduce-from-data

doctor:
	env -u PYTHONPATH $(VENV_BIN)/td3d doctor --config configs/base.yaml

test:
	env -u PYTHONPATH $(VENV_BIN)/pytest -q
	env -u PYTHONPATH $(VENV_BIN)/ruff check src tests

reproduce-debug:
	bash scripts/run_all.sh debug

reproduce-results:
	bash scripts/run_all.sh results

reproduce-from-data:
	bash scripts/run_all.sh from-data
