# otu-f26-machine-learning
Semester Fall 2026 - Machine Learning: Group 7 Final Project

**Comparing a Fully Connected network, ResNet34 and DenseNet121 for image classification on CIFAR-10 and CIFAR-100.**

This repository turns the exploratory notebook [`Group7_Final_Project_ML.ipynb`](Group7_Final_Project_ML.ipynb) into a reusable PyTorch project. It trains each architecture from scratch with the same hyperparameters across datasets. It also tracks accuracy, loss, training time and parameter count, and generates the comparison plots from the notebook's *Analysis* sections.

## Project layout

```
configs/                 Hyperparameters per model (YAML)
  fcn.yaml  resnet34.yaml  densenet121.yaml
src/cifar_bench/
  config.py              Config dataclass (YAML + CLI overrides)
  data.py                CIFAR-10/100 datasets, augmentation, train/val/test split
  models.py              FullyConnectedNet, ResNet34, DenseNet121 (+ optional CIFAR stem)
  engine.py              train / evaluate loops, best-checkpoint saving
  train.py               CLI: train one model on one dataset
  compare.py             CLI: comparison plots + summary table for a dataset
  samples.py             CLI: one example image per class
  plotting.py, utils.py
scripts/run_all.sh       Full experiment (3 models x 2 datasets + reports)
tests/                   Fast tests (no dataset download needed)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                    # quick sanity check
```

The device is picked automatically in the order CUDA, Apple MPS, CPU. Use `--device` to override it.

## Usage

```bash
# Train one model (CIFAR is downloaded to ./data on first use)
python -m cifar_bench.train --config configs/resnet34.yaml --dataset cifar10

# Quick smoke run on a small subset
python -m cifar_bench.train --config configs/densenet121.yaml --dataset cifar100 --epochs 2 --subset 2000

# Compare every finished run for a dataset
python -m cifar_bench.compare --dataset cifar10

# Example images per class
python -m cifar_bench.samples --dataset cifar100

# Everything (extra flags are forwarded to each training run)
scripts/run_all.sh
```

Each training run writes `runs/<dataset>/<model>/` containing `config.json`, `history.json` (per-epoch loss, accuracy, learning rate and time), `metrics.json` (test accuracy and loss, training time, parameter count), `best.pt` and `curves.png`.
`compare` writes `comparison.png`, `training_time.png` and `summary.csv` to `runs/<dataset>/`.

## Experimental setup

| | Fully Connected | ResNet34 / DenseNet121 |
|---|---|---|
| Optimizer | SGD, momentum 0.99 | SGD, momentum 0.9, weight decay 1e-2 |
| Learning rate | 0.01 (constant) | 0.01, ReduceLROnPlateau (factor 0.03, patience 2) |
| Epochs / batch size | 50 / 256 | 50 / 256 |
| Dropout | 0.3 after every hidden layer | 0.3 before the final Linear layer |

- **Augmentation:** random horizontal flip, ±10° rotation, affine shear/scale, and colour jitter, followed by normalisation with the per-channel training mean and std.
- **Splits:** the 50k training images are used for training. The official 10k test set is split 50/50 with a fixed seed into **validation**, used for the LR scheduler and checkpoint selection, and **test**, evaluated once with the best checkpoint.

### Differences from the notebook

- The notebook's `load_dataset` could not run as written: it used an undefined `full_test_dataset` and `train_test_split`, and it built the validation set from the wrong indices. The test-set split is now done once with `random_split`.
- The notebook trained against the test set each epoch and never used the validation set. Now validation drives the scheduler and model selection, and the test set is touched only once.
- The notebook's CIFAR-10 FCN run used `lr=0.1` with momentum 0.99 and diverged to NaN. This project uses `lr=0.01`, as stated in the notebook's hyperparameter section. Training now also stops early if the loss becomes non-finite.
- The notebook's CIFAR-100 training-time chart plotted CIFAR-10 timings. Each dataset now has its own report.
- New optional `cifar_stem: true` setting (or `--cifar-stem`): replaces the ImageNet 7×7/stride-2 stem and max-pool with a 3×3/stride-1 conv, which usually improves accuracy a lot on 32×32 images. It is off by default so results stay comparable with the notebook.
