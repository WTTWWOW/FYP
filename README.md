# FYP: self-supervised learning experiments

Final year project code for training self-supervised models (currently SimCLR on
CIFAR-10) and evaluating their frozen backbones with a k-NN classifier and a
linear probe.

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). PyTorch is installed
from the CUDA wheel index configured in `pyproject.toml`.

```bash
uv sync
```

Datasets download automatically into `data/` on first use.

## Usage

Train SimCLR with the settings in `src/fyp/configs/train.py`. The run is evaluated automatically at the end:

```bash
uv run fyp-train                 # or: uv run python -m fyp.training.simclr
```

Re-evaluate a saved run with the settings in `src/fyp/configs/eval.py`:

```bash
uv run fyp-eval outputs/2026-11-30_23-10-05     # or: uv run python -m fyp.evaluation.run <run_dir>
```

## Outputs

Each training run gets its own timestamped folder (ignored by git):

```
outputs/<YYYY-MM-DD_HH-MM-SS>/
  config.json          training settings used
  metrics.csv          loss per epoch
  model.pt             backbone weights (no projection head)
  eval/<timestamp>/
    eval_config.json   evaluation protocol used
    eval_results.json  k-NN and linear-probe top-1 accuracy (%)
```

## Repository layout

```
src/fyp/
  configs/
    train.py           training settings (model, backbone, dataset, epochs, lr, ...)
    eval.py            evaluation settings (k-NN k / temperature, linear-probe epochs, ...)
  data.py              dataset registry (get_dataset), transform wrapper, eval transform
  models.py            backbones (get_backbone) and the SimCLR model
  utils.py             seed_everything, get_device
  training/
    simclr.py          SimCLR training loop (fyp-train)
  evaluation/
    metrics.py         feature extraction, k-NN accuracy, linear-probe accuracy
    run.py             evaluate_run + CLI (fyp-eval)
notebooks/             exploratory notebooks and visual checks
```

### Extending

- **New dataset:** add an entry to `_DATASETS` in `src/fyp/data.py`, then set `trained_on_dataset` in the train config.
- **New backbone:** extend `get_backbone` in `src/fyp/models.py`.
- **New SSL method:** add a model to `models.py` and a training script next to `training/simclr.py`. Save `config.json` and `model.pt` the same way so `fyp-eval` works on its runs.
