# trash

A GPT-style language model built from scratch, step by step.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
make install
```

## Workflow (fill in as you complete each lesson)
```bash
python scripts/prepare_data.py       # raw text -> data/processed
python scripts/train_tokenizer.py    # learn BPE merges
python scripts/train.py --config configs/tiny.yaml
python scripts/evaluate.py --checkpoint checkpoints/<run>/best.pt
python scripts/generate.py --checkpoint checkpoints/<run>/best.pt --prompt "First Citizen:"
```

## Layout
- `src/trash/`  reusable library code
- `scripts/`      thin command-line entry points
- `configs/`      all hyperparameters (YAML)
- `tests/`        pytest tests
- `serving/`      optional FastAPI app
- `archive/`      early learning scripts kept for reference

## Progress
See `docs/progress.md`.
