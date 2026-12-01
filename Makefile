.PHONY: install check lint types test tune eval demo format clean

install:            ## editable install with dev tools
	pip install -e ".[dev]"

check: lint types test

lint:
	ruff check .
	ruff format --check .

types:
	mypy

test:
	pytest --cov --cov-report=term-missing

tune:               ## hyperparameter search on the dev set only, writes configs/tuned.json
	retrieval-lab tune

eval:               ## benchmark, charts, browser model, parity, regenerated READMEs
	retrieval-lab eval
	retrieval-lab plot
	node tests/web_parity.mjs
	retrieval-lab docs

demo:               ## serve the live demo locally
	python -m http.server 8000 -d docs

format:
	ruff check --fix .
	ruff format .

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage .hypothesis build *.egg-info src/*.egg-info
