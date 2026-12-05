"""Compare all finished runs for a dataset (the notebook's "Analysis" sections).

    python -m cifar_bench.compare --dataset cifar10

Reads runs/<dataset>/*/{history,metrics}.json and writes, into runs/<dataset>/:
comparison.png, training_time.png, summary.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .models import DISPLAY_NAMES, MODELS
from .plotting import plot_comparison, plot_training_time
from .utils import load_json


def collect(dataset_dir: Path) -> tuple[dict, dict]:
    histories, metrics = {}, {}
    # Keep a stable model order (fcn, resnet34, densenet121), then anything else
    run_dirs = sorted(
        (d for d in dataset_dir.iterdir() if (d / "metrics.json").exists()),
        key=lambda d: (list(MODELS).index(d.name) if d.name in MODELS else len(MODELS), d.name),
    )
    for d in run_dirs:
        histories[d.name] = load_json(d / "history.json")
        metrics[d.name] = load_json(d / "metrics.json")
    return histories, metrics


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cifar10", "cifar100"])
    p.add_argument("--output-dir", default="./runs")
    args = p.parse_args(argv)

    dataset_dir = Path(args.output_dir) / args.dataset
    if not dataset_dir.is_dir():
        raise SystemExit(f"No runs found in {dataset_dir}; train some models first.")
    histories, metrics = collect(dataset_dir)
    if not metrics:
        raise SystemExit(f"No finished runs in {dataset_dir}.")

    name = args.dataset.upper().replace("CIFAR", "CIFAR-")
    plot_comparison(histories, DISPLAY_NAMES, f"Model comparison on {name}",
                    dataset_dir / "comparison.png")
    plot_training_time({m: v["training_time_s"] for m, v in metrics.items()}, DISPLAY_NAMES,
                       f"Training time on {name}", dataset_dir / "training_time.png")

    summary = pd.DataFrame(metrics.values()).set_index("model")
    summary.insert(0, "name", [DISPLAY_NAMES.get(m, m) for m in summary.index])
    summary.to_csv(dataset_dir / "summary.csv")
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 200,
                           "display.max_columns", None):
        print(summary[["name", "parameters", "epochs_run", "best_val_acc", "test_acc",
                       "test_loss", "training_time_s"]])
    print(f"Wrote comparison.png, training_time.png, summary.csv to {dataset_dir}")


if __name__ == "__main__":
    main()
