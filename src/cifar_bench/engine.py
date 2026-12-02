"""Training / evaluation loops."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass
class History:
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    lr: list[float] = field(default_factory=list)
    epoch_time: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _run_epoch(model, loader, criterion, device, optimizer=None) -> tuple[float, float]:
    """One pass over `loader`. Trains if `optimizer` is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * inputs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, 100.0 * correct / total


def train_one_epoch(model, loader, criterion, optimizer, device) -> tuple[float, float]:
    return _run_epoch(model, loader, criterion, device, optimizer)


@torch.no_grad()
def evaluate(model, loader, criterion, device) -> tuple[float, float]:
    return _run_epoch(model, loader, criterion, device)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
    checkpoint_path: Path | None = None,
) -> tuple[History, float]:
    """Train for `epochs`, keeping the checkpoint with the best validation accuracy.

    Returns (history, total_training_time_seconds).
    """
    history = History()
    best_acc = -math.inf
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(val_loss)

        for key, value in zip(
            ("train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time"),
            (train_loss, train_acc, val_loss, val_acc, lr, time.perf_counter() - t0),
        ):
            getattr(history, key).append(value)

        print(
            f"Epoch [{epoch:>3}/{epochs}] "
            f"train loss {train_loss:.4f} acc {train_acc:6.2f}% | "
            f"val loss {val_loss:.4f} acc {val_acc:6.2f}% | lr {lr:.2e}",
            flush=True,
        )

        if not math.isfinite(train_loss):
            print("Training loss is not finite; stopping early (try a smaller lr / momentum).")
            break

        if checkpoint_path is not None and val_acc > best_acc:
            best_acc = val_acc
            torch.save({"epoch": epoch, "model_state": model.state_dict(), "val_acc": val_acc},
                       checkpoint_path)

    total_time = time.perf_counter() - start
    print(f"Total training time: {total_time:.1f}s")
    return history, total_time
