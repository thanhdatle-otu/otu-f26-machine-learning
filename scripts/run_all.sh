#!/usr/bin/env bash
# Reproduce the full experiment: 3 models x 2 datasets, then the comparison reports.
# Extra arguments are forwarded to every training run, e.g.  scripts/run_all.sh --epochs 5 --subset 5000
#
# Python interpreter, in order of preference:
#   1. $PYTHON, if set           (e.g. PYTHON=/path/to/python scripts/run_all.sh)
#   2. this project's .venv      (created by the README's Setup steps)
#   3. python3 / python on PATH
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
elif [[ -x .venv/bin/python ]]; then
  PY=.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then
  PY=python3
elif command -v python >/dev/null 2>&1; then
  PY=python
else
  echo "error: no Python interpreter found. Install Python 3.10+ first." >&2
  exit 1
fi

if ! "$PY" -c "import cifar_bench, torch, torchvision" >/dev/null 2>&1; then
  cat >&2 <<EOF
error: '$PY' cannot import cifar_bench / torch / torchvision.
Set up the project environment first (from $(pwd)):

    python3 -m venv .venv
    .venv/bin/pip install -e ".[dev]"

then re-run: scripts/run_all.sh $*
EOF
  exit 1
fi
echo "Using Python: $PY"

for dataset in cifar10 cifar100; do
  for model in fcn resnet34 densenet121; do
    "$PY" -m cifar_bench.train --config "configs/${model}.yaml" --dataset "$dataset" "$@"
  done
  "$PY" -m cifar_bench.compare --dataset "$dataset"
done
