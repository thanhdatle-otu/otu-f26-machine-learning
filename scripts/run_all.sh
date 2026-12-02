#!/usr/bin/env bash
# Reproduce the full experiment: 3 models x 2 datasets, then the comparison reports.
# Extra arguments are forwarded to every training run, e.g.  scripts/run_all.sh --epochs 5 --subset 5000
set -euo pipefail
cd "$(dirname "$0")/.."

for dataset in cifar10 cifar100; do
  for model in fcn resnet34 densenet121; do
    python -m cifar_bench.train --config "configs/${model}.yaml" --dataset "$dataset" "$@"
  done
  python -m cifar_bench.compare --dataset "$dataset"
done
