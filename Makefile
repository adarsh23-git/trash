.PHONY: install test lint train generate

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts

train:
	python scripts/train.py --config configs/tiny.yaml

generate:
	python scripts/generate.py --checkpoint checkpoints/latest/best.pt --prompt "First Citizen:"
