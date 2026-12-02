"""Matplotlib figures: per-run curves, cross-model comparison, training time, samples."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")  # headless; figures are written to disk
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"fcn": "tab:blue", "resnet34": "tab:green", "densenet121": "tab:red"}


def plot_run(history: Mapping[str, list[float]], title: str, out_path: str | Path) -> None:
    """Loss and accuracy curves (train vs validation) for one run."""
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5))
    ax_loss.plot(epochs, history["train_loss"], label="Train")
    ax_loss.plot(epochs, history["val_loss"], label="Validation")
    ax_loss.set(title=f"{title}: loss", xlabel="Epoch", ylabel="Loss")
    ax_acc.plot(epochs, history["train_acc"], label="Train")
    ax_acc.plot(epochs, history["val_acc"], label="Validation")
    ax_acc.set(title=f"{title}: accuracy", xlabel="Epoch", ylabel="Accuracy (%)")
    for ax in (ax_loss, ax_acc):
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_comparison(
    histories: Mapping[str, Mapping[str, list[float]]],
    labels: Mapping[str, str],
    title: str,
    out_path: str | Path,
) -> None:
    """2x2 grid: train/val loss and train/val accuracy for every model."""
    panels = [
        ("train_loss", "Train loss", "Loss"),
        ("val_loss", "Validation loss", "Loss"),
        ("train_acc", "Train accuracy", "Accuracy (%)"),
        ("val_acc", "Validation accuracy", "Accuracy (%)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for ax, (key, panel_title, ylabel) in zip(axes.flat, panels):
        for model, hist in histories.items():
            values = hist[key]
            ax.plot(np.arange(1, len(values) + 1), values,
                    color=COLORS.get(model), label=labels.get(model, model))
        ax.set(title=panel_title, xlabel="Epoch", ylabel=ylabel)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_training_time(times: Mapping[str, float], labels: Mapping[str, str],
                       title: str, out_path: str | Path) -> None:
    names = list(times)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar([labels.get(n, n) for n in names], [times[n] for n in names],
                  color=[COLORS.get(n, "tab:gray") for n in names], width=0.5)
    ax.bar_label(bars, fmt="%.0f s")
    ax.set(title=title, xlabel="Model", ylabel="Training time (s)")
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_samples(dataset, classes: Sequence[str], mean, std, out_path: str | Path,
                 ncols: int = 10) -> None:
    """One example image per class from a (normalised) torchvision dataset."""
    targets = np.asarray(dataset.targets)
    nrows = int(np.ceil(len(classes) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 1.6, nrows * 1.8))
    mean, std = np.asarray(mean)[:, None, None], np.asarray(std)[:, None, None]
    for i, ax in enumerate(np.atleast_1d(axes).flat):
        ax.axis("off")
        if i >= len(classes):
            continue
        img, _ = dataset[int(np.flatnonzero(targets == i)[0])]
        img = np.clip(img.numpy() * std + mean, 0, 1).transpose(1, 2, 0)
        ax.imshow(img)
        ax.set_title(classes[i], fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
