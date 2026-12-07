PYTHON = python3

.PHONY: install test lint experiments clean

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	ruff check modules scripts tests

experiments:
	$(PYTHON) scripts/run_experiments.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage
