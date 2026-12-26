# TS-RSI command surface (see README.md for full reproduction order)
# All targets MUST run inside the conda env `ts-rsi`:
#   conda activate ts-rsi && make <target>
# or
#   conda run -n ts-rsi make <target>
# On Windows machines without GNU make, run the equivalent:
#   conda run -n ts-rsi python scripts/<script>.py
PYTHON ?= python

.PHONY: setup test data-check calibrate-lr baseline prepare-meta-bank llm-smoke smoke search meta-audit audit final report clean-smoke

setup:
	$(PYTHON) scripts/setup_check.py

test:
	$(PYTHON) -m pytest tests -q

data-check:
	$(PYTHON) scripts/data_check.py

calibrate-lr:
	$(PYTHON) scripts/calibrate_lr.py

baseline:
	$(PYTHON) scripts/baseline.py

prepare-meta-bank:
	$(PYTHON) scripts/prepare_meta_bank.py

llm-smoke:
	$(PYTHON) scripts/llm_smoke.py

smoke:
	$(PYTHON) scripts/smoke.py

search:
	$(PYTHON) scripts/search.py

meta-audit:
	$(PYTHON) scripts/meta_audit.py

audit:
	$(PYTHON) scripts/audit.py

final:
	$(PYTHON) scripts/final_test.py

report:
	$(PYTHON) scripts/report.py

clean-smoke:
	$(PYTHON) -c "import shutil, pathlib; shutil.rmtree('.smoke', ignore_errors=True)"
