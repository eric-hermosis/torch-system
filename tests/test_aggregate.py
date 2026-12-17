from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch import Tensor, distributed, multiprocessing
from torch.nn import Linear
from torch.nn.parallel import DistributedDataParallel

from torchsystem import Aggregate, Compiler, Context


def test_aggregate_delegates_to_network() -> None:
    network = Linear(1, 1)
    model = Aggregate(network)
    assert model.unwrapped is network
    assert model.context is None
    inputs = torch.ones(1, 1)
    with model.no_sync():
        torch.testing.assert_close(model(inputs), network(inputs))
    model.eval()
    assert not network.training
    model.train()
    assert network.training
    for attribute in ("phase", "id", "initialize", "is_initialized", "onphase", "onepoch"):
        assert not hasattr(model, attribute)
    with pytest.raises(TypeError, match="network"):
        Aggregate(None)


def test_preparation_once_per_aggregate(monkeypatch: pytest.MonkeyPatch) -> None:
    network = Linear(1, 1)
    compile_network = Mock()
    monkeypatch.setattr(network, "compile", compile_network)
    model = Aggregate(network)
    compiler = Compiler[Aggregate](Context("cpu"))
    assert compiler.compile(model) is model
    assert compiler.compile(model) is model
    compile_network.assert_called_once_with(backend="inductor")
    with pytest.raises(ValueError, match="fresh aggregate"):
        compiler.compile(model, context=Context("cpu", backend=None))


def test_optimizer_must_be_constructed_on_target() -> None:
    model = Aggregate(Linear(1, 1))
    model.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    with pytest.raises(ValueError, match="before creating the optimizer"):
        model.prepare(Context("meta", backend=None))
    assert model.network.weight.device.type == "cpu"


def test_parallel_parameters_must_be_in_network(monkeypatch: pytest.MonkeyPatch) -> None:
    model = Aggregate(Linear(1, 1))
    model.other = Linear(1, 1)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(ValueError, match="trainable parameters"):
        model.prepare(Context(devices=["cuda:0", "cuda:1"]))


class Regressor(Aggregate):
    def fit(self, inputs: Tensor) -> None:
        self(inputs).sum().backward()


def distributed_worker(rank: int, address: str) -> None:
    distributed.init_process_group(
        "gloo", init_method=address, rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        context = Context("cpu", distributed=True, backend="eager")
        compiler = Compiler[Regressor](context)

        @compiler.step
        def build() -> Regressor:
            return Regressor(Linear(1, 1, bias=False))

        model = compiler.compile()
        assert isinstance(model.network, DistributedDataParallel)
        assert model.context is context
        assert list(model.unwrapped.state_dict()) == ["weight"]
        inputs = torch.tensor([[float(rank + 1)]])
        with model.no_sync():
            model.fit(inputs)
        torch.testing.assert_close(model.unwrapped.weight.grad, inputs)
        model.fit(inputs)
        # Each worker accumulates twice its local input. Averaging gives (2 + 4) / 2.
        torch.testing.assert_close(model.unwrapped.weight.grad, torch.tensor([[3.0]]))
        restored = Linear(1, 1, bias=False)
        restored.load_state_dict(model.unwrapped.state_dict())
        torch.testing.assert_close(restored(inputs), model(inputs))
    finally:
        distributed.destroy_process_group()


@pytest.mark.skipif(
    not distributed.is_available() or not distributed.is_gloo_available(),
    reason="PyTorch needs Gloo support",
)
def test_distributed_training(tmp_path: Path) -> None:
    multiprocessing.spawn(distributed_worker, args=((tmp_path / "group").as_uri(),), nprocs=2)
