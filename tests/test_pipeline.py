"""Fast tests that run without downloading CIFAR (random tensors stand in for images)."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cifar_bench.config import Config
from cifar_bench.data import DATASETS, build_transforms
from cifar_bench.engine import evaluate, fit
from cifar_bench.models import build_model, count_parameters


@pytest.mark.parametrize("name", ["fcn", "resnet34", "densenet121"])
@pytest.mark.parametrize("cifar_stem", [False, True])
@pytest.mark.parametrize("num_classes", [10, 100])
def test_model_output_shape(name, cifar_stem, num_classes):
    model = build_model(name, num_classes, dropout=0.3, cifar_stem=cifar_stem).eval()
    with torch.no_grad():
        out = model(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, num_classes)
    assert count_parameters(model) > 0


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("vgg", 10)


def test_transforms_normalise():
    from PIL import Image

    spec = DATASETS["cifar10"]
    img = Image.new("RGB", (32, 32), color=(128, 64, 32))
    for train in (True, False):
        x = build_transforms(spec, train=train)(img)
        assert x.shape == (3, 32, 32)


def test_fit_learns_and_checkpoints(tmp_path):
    torch.manual_seed(0)
    # Easy toy problem: channel 0 is shifted by +1 / -1 depending on the class
    y = torch.randint(0, 2, (256,))
    x = 0.5 * torch.randn(256, 3, 32, 32)
    x[:, 0] += (2 * y - 1).float().view(-1, 1, 1)
    loader = DataLoader(TensorDataset(x, y), batch_size=64, shuffle=True)

    model = build_model("fcn", 2, dropout=0.0)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    ckpt = tmp_path / "best.pt"
    history, seconds = fit(model, loader, loader, nn.CrossEntropyLoss(), opt,
                           torch.device("cpu"), epochs=5, scheduler=sched, checkpoint_path=ckpt)

    assert len(history.train_loss) == 5 and seconds > 0
    assert history.train_loss[-1] < history.train_loss[0]
    assert ckpt.exists()
    _, acc = evaluate(model, loader, nn.CrossEntropyLoss(), torch.device("cpu"))
    assert acc > 80


def test_config_overrides(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text("model: fcn\nlr: 0.5\n")
    cfg = Config.from_yaml(path, lr=None, epochs=3, dataset="cifar100")
    assert (cfg.model, cfg.lr, cfg.epochs, cfg.dataset) == ("fcn", 0.5, 3, "cifar100")
    assert cfg.run_dir.parts[-2:] == ("cifar100", "fcn")

    path.write_text("not_a_key: 1\n")
    with pytest.raises(ValueError):
        Config.from_yaml(path)
