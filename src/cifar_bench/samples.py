"""Save a grid with one (augmented) training image per class.

    python -m cifar_bench.samples --dataset cifar10
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import build_transforms, get_spec
from .plotting import plot_samples


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["cifar10", "cifar100"])
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--out", default=None, help="output PNG (default runs/<dataset>/samples.png)")
    p.add_argument("--no-augment", action="store_true")
    args = p.parse_args(argv)

    spec = get_spec(args.dataset)
    ds = spec.cls(root=f"{args.data_dir}/{args.dataset}", train=True, download=True,
                  transform=build_transforms(spec, train=True, augment=not args.no_augment))
    out = Path(args.out or f"runs/{args.dataset}/samples.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    plot_samples(ds, spec.classes, spec.mean, spec.std, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
