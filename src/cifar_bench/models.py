"""Model zoo: Fully Connected network, ResNet34 and DenseNet121 (trained from scratch)."""

from __future__ import annotations

from typing import Callable, Sequence

import torch.nn as nn
from torchvision import models as tv_models


def classifier_head(in_features: int, num_classes: int, dropout: float) -> nn.Sequential:
    """Dropout + Linear head that replaces the torchvision classifier."""
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))


class FullyConnectedNet(nn.Module):
    """MLP over flattened pixels: [Linear -> Dropout -> LeakyReLU] x N -> Linear."""

    def __init__(
        self,
        num_classes: int,
        hidden_layers: Sequence[int] = (1024, 1024, 1024, 1024),
        activation: type[nn.Module] = nn.LeakyReLU,
        input_size: int = 3 * 32 * 32,
        dropout: float = 0.3,
    ):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        in_dim = input_size
        for width in hidden_layers:
            layers += [nn.Linear(in_dim, width), nn.Dropout(dropout), activation()]
            in_dim = width
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def _cifar_stem_resnet(model: nn.Module) -> None:
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()


def _cifar_stem_densenet(model: nn.Module) -> None:
    out_ch = model.features.conv0.out_channels
    model.features.conv0 = nn.Conv2d(3, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
    model.features.pool0 = nn.Identity()


def create_fcn(num_classes: int, dropout: float = 0.3, **_) -> nn.Module:
    return FullyConnectedNet(num_classes, dropout=dropout)


def create_resnet34(num_classes: int, dropout: float = 0.3, cifar_stem: bool = False) -> nn.Module:
    model = tv_models.resnet34(weights=None)
    if cifar_stem:
        _cifar_stem_resnet(model)
    model.fc = classifier_head(model.fc.in_features, num_classes, dropout)
    return model


def create_densenet121(num_classes: int, dropout: float = 0.3, cifar_stem: bool = False) -> nn.Module:
    model = tv_models.densenet121(weights=None)
    if cifar_stem:
        _cifar_stem_densenet(model)
    model.classifier = classifier_head(model.classifier.in_features, num_classes, dropout)
    return model


MODELS: dict[str, Callable[..., nn.Module]] = {
    "fcn": create_fcn,
    "resnet34": create_resnet34,
    "densenet121": create_densenet121,
}

DISPLAY_NAMES = {"fcn": "Fully Connected", "resnet34": "ResNet34", "densenet121": "DenseNet121"}


def build_model(name: str, num_classes: int, dropout: float = 0.3, cifar_stem: bool = False) -> nn.Module:
    try:
        factory = MODELS[name.lower()]
    except KeyError:
        raise ValueError(f"Unknown model {name!r}; choose from {sorted(MODELS)}") from None
    return factory(num_classes, dropout=dropout, cifar_stem=cifar_stem)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
