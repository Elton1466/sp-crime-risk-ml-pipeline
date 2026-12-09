.PHONY: install lint typecheck test preprocess experiments synthetic docker-build docker-run

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check modules scripts tests

typecheck:
	mypy modules

test:
	pytest --cov=modules --cov-report=term-missing --cov-fail-under=80

preprocess:
	sp-crime-risk preprocess

experiments:
	sp-crime-risk train

synthetic:
	sp-crime-risk train --synthetic --iterations 5

docker-build:
	docker build -t sp-crime-risk-ml-pipeline .

docker-run:
	docker run --rm sp-crime-risk-ml-pipeline
