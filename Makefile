.PHONY: install test check lint demo clean

PYTHON ?= python3
DEMO_DIR ?= artifacts/demo

install:
	$(PYTHON) -m pip install -e .

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

check:
	$(PYTHON) -m compileall -q src tests
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

lint:
	$(PYTHON) -m ruff check src tests
	$(PYTHON) -m mypy

demo:
	mkdir -p $(DEMO_DIR)
	PYTHONPATH=src $(PYTHON) -m prime_obs extract tests/fixtures/layout_baseline.mlir --output $(DEMO_DIR)/baseline.prime.json --compiler-version 3.7.0 --target cuda:80 --kernel layout_example --timestamp 2026-08-03T16:00:00Z --metric kernel.duration_ns=1000:ns
	PYTHONPATH=src $(PYTHON) -m prime_obs extract tests/fixtures/layout_candidate.mlir --output $(DEMO_DIR)/candidate.prime.json --compiler-version 3.7.0 --target cuda:80 --kernel layout_example --timestamp 2026-08-03T16:00:00Z --metric kernel.duration_ns=1250:ns
	PYTHONPATH=src $(PYTHON) -m prime_obs diff $(DEMO_DIR)/baseline.prime.json $(DEMO_DIR)/candidate.prime.json --exit-zero

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p) for root in (pathlib.Path('src'), pathlib.Path('tests')) for p in root.rglob('__pycache__')]"
