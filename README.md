# Feature Learning & Catastrophic Forgetting in Synaptic Intelligence

**Guidelines of the project:** [`guidelines.md`](guidelines.md).

## Setup

This repository uses [`uv`](https://docs.astral.sh/uv/) for environment management and script execution:

```bash
uv venv
uv pip install -r requirements.txt
```


## Reproducing Experiments

Run each entrypoint from the repository root with `uv run`:

```bash
# Split MNIST
uv run split_mnist.py

# Permuted MNIST (omega correlations, probes)
uv run permuted_mnist.py

# Joint Permuted MNIST
uv run joint_permuted_mnist.py

# Pixel-permutation similarity
uv run task_similarity.py
```

## Reproducing Figures

Generate the PNG and PDF figures:

```bash
uv run plots.py
```
