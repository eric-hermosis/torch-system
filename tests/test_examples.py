import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.optim import SGD

from examples import checkpoint

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("example", ["mnist-mlp", "cifar-vit"])
def test_offline_training_and_resume(tmp_path, example):
    script = ROOT / "examples" / example / "main.py"

    def run(*args):
        subprocess.run(
            [sys.executable, str(script), "--smoke", *args],
            cwd=tmp_path,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
            check=True,
            timeout=120,
        )

    run()
    (path,) = (tmp_path / "data/weights").glob("*.pth")
    first = torch.load(path, weights_only=True)
    assert first["epoch"] == 1
    if example == "cifar-vit":
        assert first["nn"]["head.weight"].size(0) == 10
    run("--resume", str(path))
    second = torch.load(path, weights_only=True)
    assert second["epoch"] == 2
    assert any(not torch.equal(second["nn"][k], v) for k, v in first["nn"].items())


def test_explicit_checkpoint_modes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = SimpleNamespace(resume=None, weights=None, lr=0.001, batch_size=4)

    def build():
        net = nn.Linear(2, 1)
        model = SimpleNamespace(
            unwrapped=net,
            optimizer=SGD(net.parameters(), lr=args.lr),
            name="linear",
            hash="v2-test",
            epoch=0,
        )
        checkpoint.prepare(model, args, "test")
        return model

    first = build()
    first.epoch = 5
    checkpoint.save(first)
    path = first.checkpoint_path
    args.lr = 0.1
    fresh = build()
    assert fresh.epoch == 0 and fresh.checkpoint_path != path
    args.resume = path
    with pytest.raises(ValueError, match="configuration mismatch"):
        build()
    args.resume = tmp_path / "missing"
    with pytest.raises(FileNotFoundError):
        build()
    args.resume = None
    args.weights = path
    new = build()
    assert torch.equal(new.unwrapped.weight, first.unwrapped.weight)
    assert new.optimizer.param_groups[0]["lr"] == 0.1
    assert new.epoch == 0 and new.checkpoint_path != path

    def fail(state, destination):
        destination.write_bytes(b"partial checkpoint")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    first.epoch = 6
    with pytest.raises(OSError, match="disk full"):
        checkpoint.save(first)
    assert torch.load(path, weights_only=True)["epoch"] == 5
    assert list(path.parent.iterdir()) == [path]


@pytest.fixture
def example_module(monkeypatch):
    def load(example, name):
        monkeypatch.syspath_prepend(str(ROOT / "examples" / example))
        return import_module(f"src.{name}")

    before = set(sys.modules)
    yield load
    for name in set(sys.modules) - before:
        if name == "src" or name.startswith("src."):
            del sys.modules[name]


def test_mnist_weighted_loss_and_inference(example_module):
    training = example_module("mnist-mlp", "training")
    observed = []

    def evaluate(inputs, targets):
        assert torch.is_inference_mode_enabled()
        return inputs.mean()

    loader = [(torch.tensor([1.0, 3.0]), torch.zeros(2)), (torch.tensor([8.0]), torch.zeros(1))]
    training.producer.dispatch = observed.append
    model = SimpleNamespace(evaluate=evaluate, eval=lambda: None)
    training.evaluate(model, loader, "cpu")
    assert observed[0].results["loss"].item() == 4
    with pytest.raises(ValueError, match="empty"):
        training.evaluate(model, [], "cpu")


def test_cifar_metrics_are_phase_local(example_module):
    training = example_module("cifar-vit", "training")
    metrics = example_module("cifar-vit", "metrics").Metrics()
    model = SimpleNamespace(
        train=lambda: None,
        eval=lambda: None,
        metrics=metrics,
        fit=lambda x, y: (y, x.mean()),
        evaluate=lambda x, y: (y + 1, x.mean()),
    )
    observed = []
    training.producer.dispatch = observed.append
    loader = [(torch.tensor([1.0, 3.0]), torch.zeros(2)), (torch.tensor([8.0]), torch.zeros(1))]
    training.train(model, loader, "cpu")
    training.evaluate(model, loader[:1], "cpu")
    training.train(model, loader, "cpu")
    assert [e.results["accuracy"].item() for e in observed] == [1, 0, 1]
    assert [e.results["loss"].item() for e in observed] == [4, 2, 4]
    with pytest.raises(ValueError, match="empty"):
        training.train(model, [], "cpu")


def test_reject_inconsistent_checkpoint_before_loading(tmp_path):
    net = nn.Linear(1, 1)
    first = net.weight.detach().clone()
    model = SimpleNamespace(
        unwrapped=net,
        optimizer=SGD(net.parameters(), lr=0.001),
        name="linear",
        hash="test",
        epoch=0,
    )
    args = SimpleNamespace(resume=None, weights=None, batch_size=4)
    checkpoint.prepare(model, args, "test")
    args.resume = tmp_path / "model.pth"
    model.checkpoint_path = args.resume
    checkpoint.save(model)
    state = torch.load(args.resume, weights_only=True)
    state["nn"]["weight"].zero_()
    state["epoch"] = -1
    torch.save(state, args.resume)
    with pytest.raises(ValueError, match="epoch"):
        checkpoint.prepare(model, args, "test")
    state["epoch"] = 10
    state["optimizer"]["param_groups"][0]["lr"] = 0.2
    torch.save(state, args.resume)
    with pytest.raises(ValueError, match="parameter groups"):
        checkpoint.prepare(model, args, "test")
    assert torch.equal(net.weight, first)
    assert model.epoch == 0
