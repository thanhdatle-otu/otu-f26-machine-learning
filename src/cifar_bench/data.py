"""CIFAR-10 / CIFAR-100 loading, augmentation and train / validation / test splits."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import transforms
from torchvision.datasets import CIFAR10, CIFAR100, VisionDataset

CIFAR10_CLASSES = ("plane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")

CIFAR100_CLASSES = (
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle",
    "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar",
    "cattle", "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile",
    "cup", "dinosaur", "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
    "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster",
    "man", "maple_tree", "motorcycle", "mountain", "mouse", "mushroom", "oak_tree", "orange",
    "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree", "plain", "plate", "poppy",
    "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea", "seal",
    "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider", "squirrel", "streetcar",
    "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman",
    "worm",
)


@dataclass(frozen=True)
class DatasetSpec:
    cls: type[VisionDataset]
    num_classes: int
    classes: tuple[str, ...]
    # Per-channel statistics of the training split (precomputed; see compute_mean_std)
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


DATASETS: dict[str, DatasetSpec] = {
    "cifar10": DatasetSpec(CIFAR10, 10, CIFAR10_CLASSES,
                           (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": DatasetSpec(CIFAR100, 100, CIFAR100_CLASSES,
                            (0.5071, 0.4865, 0.4409), (0.2009, 0.1984, 0.2023)),
}

INPUT_SHAPE = (3, 32, 32)


def get_spec(name: str) -> DatasetSpec:
    try:
        return DATASETS[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(DATASETS)}") from None


def build_transforms(spec: DatasetSpec, train: bool, augment: bool = True) -> transforms.Compose:
    steps: list = []
    if train and augment:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.RandomAffine(0, shear=10, scale=(0.8, 1.2)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std)]
    return transforms.Compose(steps)


def load_datasets(
    name: str,
    root: str = "./data",
    val_fraction: float = 0.5,
    augment: bool = True,
    seed: int = 42,
    subset: int | None = None,
) -> tuple[Dataset, Dataset, Dataset]:
    """Return (train, val, test).

    The official training split is used for training. The official test split is
    divided (seeded, reproducible) into validation (model selection / LR schedule)
    and a held-out test set reported once at the end.
    """
    spec = get_spec(name)
    root = f"{root}/{name}"
    train = spec.cls(root=root, train=True, download=True,
                     transform=build_transforms(spec, train=True, augment=augment))
    full_test = spec.cls(root=root, train=False, download=True,
                         transform=build_transforms(spec, train=False))

    if subset is not None:
        g = torch.Generator().manual_seed(seed)
        train = Subset(train, torch.randperm(len(train), generator=g)[:subset].tolist())

    val_len = int(len(full_test) * val_fraction)
    val, test = random_split(
        full_test, [val_len, len(full_test) - val_len],
        generator=torch.Generator().manual_seed(seed),
    )
    return train, val, test


def build_loaders(
    train: Dataset, val: Dataset, test: Dataset,
    batch_size: int = 256, num_workers: int = 2, pin_memory: bool = False,
) -> dict[str, DataLoader]:
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin_memory,
              persistent_workers=num_workers > 0)
    return {
        "train": DataLoader(train, shuffle=True, **kw),
        "val": DataLoader(val, shuffle=False, **kw),
        "test": DataLoader(test, shuffle=False, **kw),
    }


def compute_mean_std(name: str, root: str = "./data") -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel mean / std of the raw training split (to recompute DATASETS stats)."""
    spec = get_spec(name)
    ds = spec.cls(root=f"{root}/{name}", train=True, download=True, transform=transforms.ToTensor())
    loader = DataLoader(ds, batch_size=1000, shuffle=False)
    total, s, sq = 0, torch.zeros(3), torch.zeros(3)
    for x, _ in loader:
        x = x.flatten(2)  # B, C, H*W
        total += x.shape[0] * x.shape[2]
        s += x.sum(dim=(0, 2))
        sq += (x ** 2).sum(dim=(0, 2))
    mean = s / total
    std = (sq / total - mean ** 2).sqrt()
    return mean, std
