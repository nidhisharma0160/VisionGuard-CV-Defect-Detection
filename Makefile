.PHONY: all pipeline data train eval export benchmark infer_video test lint clean

PYTHON ?= $(shell if [ -d ".venv" ]; then echo ".venv/bin/python"; else echo "python3"; fi)

all: pipeline

pipeline:
	bash run_all.sh

data:
	$(PYTHON) scripts/download_data.py

train:
	$(PYTHON) scripts/train.py

eval:
	$(PYTHON) scripts/eval.py

export:
	$(PYTHON) scripts/export.py

benchmark:
	$(PYTHON) scripts/benchmark.py

infer_video:
	$(PYTHON) scripts/infer_video.py

test:
	$(PYTHON) -m pytest -v tests/

lint:
	$(PYTHON) -m ruff check .

clean:
	rm -rf model_assets/ data/ results/ __pycache__ .pytest_cache .venv
