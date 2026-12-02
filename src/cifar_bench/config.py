"""Experiment configuration: YAML file + command-line overrides."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Config:
    # What to train
    model: str = "resnet34"  # fcn | resnet34 | densenet121
    dataset: str = "cifar10"  # cifar10 | cifar100

    # Optimisation (defaults follow the notebook's "Hyperparameters" section)
    epochs: int = 50
    batch_size: int = 256
    lr: float = 1e-2
    momentum: float = 0.9
    weight_decay: float = 1e-2
    dropout: float = 0.3

    # ReduceLROnPlateau on validation loss; set use_scheduler=False to disable
    use_scheduler: bool = True
    scheduler_factor: float = 3e-2
    scheduler_patience: int = 2

    # Replace the ImageNet stem (7x7/2 conv + maxpool) with a 3x3/1 conv for 32x32 inputs.
    # False reproduces the notebook exactly.
    cifar_stem: bool = False

    # Data
    data_dir: str = "./data"
    val_fraction: float = 0.5  # fraction of the official test split used for validation
    augment: bool = True
    num_workers: int = 2
    subset: int | None = None  # use only N training images (quick debugging runs)

    # Runtime
    seed: int = 42
    device: str = "auto"  # auto | cuda | mps | cpu
    output_dir: str = "./runs"

    @classmethod
    def from_yaml(cls, path: str | Path, **overrides: Any) -> "Config":
        with open(path) as f:
            values = yaml.safe_load(f) or {}
        values.update({k: v for k, v in overrides.items() if v is not None})
        known = {f.name for f in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**values)

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.dataset / self.model

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
