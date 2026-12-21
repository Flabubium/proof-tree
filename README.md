# Proof Tree

Proof Tree compares how language models represent Lean statements and predict reference proofs from Mathlib.

## Usage

From the repository root, with Python 3.12+ and `uv`:

```sh
uv sync --locked
uv run proof-tree prepare runs/cohort.json
uv run proof-tree capture runs/cohort.json runs/dev.npz --model debug
uv run proof-tree capture runs/cohort.json runs/ablated.npz --model debug --zero-mlp 2
uv run proof-tree effects runs/dev.npz runs/ablated.npz
```

`capture` defaults to CPU, the development split and all forwarded tokens. Use `--device cuda:0` for a GPU. Reuse the same cohort across models and choose a fresh output path for each run. Keep each `.npz` index beside its `.npz.tensors/` directory.

## File structure

```text
configs/algebra.toml     Dataset, model revisions and capture settings
src/math_circuits/
  cli.py                 Command-line interface
  data.py                Mathlib loading and cohort sampling
  models.py              Model loading, activation hooks and ablation
  storage.py             Capture persistence and retrieval
  representations.py     Token selection and pooling
  analysis.py            Similarity, probing and intervention metrics
src/experiments/         Experiment-specific code
tests/                   Offline pipeline and analysis tests
```

## Offline analysis

All commands take saved capture indices; no model weights are needed.

| Command | Purpose |
| --- | --- |
| `compare LEFT RIGHT` | Measure layerwise centred kernel alignment (CKA) on matched examples. |
| `probe TRAIN DEV` | Predict mathematical domains from boundary residuals and report macro F1 per layer. |
| `effects CLEAN ABLATED` | Summarise changes in proof bits per byte by domain. Positive means worse prediction. |
| `activation-effects CLEAN ABLATED` | Report per-token, per-layer activation distances and cosine similarity as JSON Lines. |

Use `uv run proof-tree compare --help` for component and pooling options. The default comparison uses residuals at the last prompt token.
