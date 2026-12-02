"""Train one model on one dataset.

    python -m cifar_bench.train --config configs/resnet34.yaml --dataset cifar10
    python -m cifar_bench.train --config configs/fcn.yaml --dataset cifar100 --epochs 5 --subset 2000

Writes to runs/<dataset>/<model>/: config.json, history.json, metrics.json, best.pt, curves.png
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.optim as optim

from .config import Config
from .data import build_loaders, get_spec, load_datasets
from .engine import evaluate, fit
from .models import DISPLAY_NAMES, build_model, count_parameters
from .plotting import plot_run
from .utils import get_device, save_json, set_seed


def parse_args(argv=None) -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="YAML config (see configs/)")
    p.add_argument("--dataset", choices=["cifar10", "cifar100"])
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, dest="batch_size")
    p.add_argument("--lr", type=float)
    p.add_argument("--subset", type=int, help="train on only N images (debugging)")
    p.add_argument("--device", help="auto | cuda | mps | cpu")
    p.add_argument("--num-workers", type=int, dest="num_workers")
    p.add_argument("--data-dir", dest="data_dir")
    p.add_argument("--output-dir", dest="output_dir")
    p.add_argument("--seed", type=int)
    p.add_argument("--cifar-stem", action="store_true", default=None, dest="cifar_stem",
                   help="use a 3x3 stride-1 stem for ResNet/DenseNet (better on 32x32)")
    args = vars(p.parse_args(argv))
    return Config.from_yaml(args.pop("config"), **args)


def run(cfg: Config) -> dict:
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    spec = get_spec(cfg.dataset)
    run_dir = cfg.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    save_json(cfg.to_dict(), run_dir / "config.json")

    train_ds, val_ds, test_ds = load_datasets(
        cfg.dataset, cfg.data_dir, cfg.val_fraction, cfg.augment, cfg.seed, cfg.subset)
    loaders = build_loaders(train_ds, val_ds, test_ds, cfg.batch_size, cfg.num_workers,
                            pin_memory=device.type == "cuda")

    model = build_model(cfg.model, spec.num_classes, cfg.dropout, cfg.cifar_stem).to(device)
    n_params = count_parameters(model)
    print(f"{DISPLAY_NAMES.get(cfg.model, cfg.model)} on {cfg.dataset} | {n_params:,} params | "
          f"device={device} | train/val/test = {len(train_ds)}/{len(val_ds)}/{len(test_ds)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
                          weight_decay=cfg.weight_decay)
    scheduler = (optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.scheduler_factor, patience=cfg.scheduler_patience)
        if cfg.use_scheduler else None)

    ckpt = run_dir / "best.pt"
    history, train_time = fit(model, loaders["train"], loaders["val"], criterion, optimizer,
                              device, cfg.epochs, scheduler, checkpoint_path=ckpt)

    # Final, one-off evaluation on the held-out test split using the best-validation weights
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device)
        model.load_state_dict(state["model_state"])
        best_epoch = state["epoch"]
    else:
        best_epoch = len(history.val_acc)
    test_loss, test_acc = evaluate(model, loaders["test"], criterion, device)
    print(f"Test (best epoch {best_epoch}): loss {test_loss:.4f} acc {test_acc:.2f}%")

    metrics = {
        "model": cfg.model,
        "dataset": cfg.dataset,
        "parameters": n_params,
        "training_time_s": train_time,
        "epochs_run": len(history.train_loss),
        "best_epoch": best_epoch,
        "best_val_acc": max(history.val_acc) if history.val_acc else None,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "device": str(device),
    }
    save_json(history.to_dict(), run_dir / "history.json")
    save_json(metrics, run_dir / "metrics.json")
    plot_run(history.to_dict(), f"{DISPLAY_NAMES.get(cfg.model, cfg.model)} ({cfg.dataset})",
             run_dir / "curves.png")
    print(f"Saved results to {run_dir}")
    return metrics


def main(argv=None) -> None:
    run(parse_args(argv))


if __name__ == "__main__":
    main()
