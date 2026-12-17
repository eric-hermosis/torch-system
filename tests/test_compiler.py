from unittest.mock import Mock

import pytest
import torch
from torch import Tensor, argmax, tensor, zeros
from torch.nn import CrossEntropyLoss, Dropout, Flatten, Linear, Module, ReLU, Sequential
from torch.optim import Adam, Optimizer

from torchsystem.compiler import Compiler, Context, Depends, current_context
from torchsystem.domain import Aggregate


class MLP(Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int, dropout: float = 0.5):
        super(MLP, self).__init__()
        self.layers = Sequential(
            Flatten(),
            Linear(input_size, hidden_size),
            ReLU(),
            Dropout(dropout),
            Linear(hidden_size, output_size),
        )

    def forward(self, features: Tensor) -> Tensor:
        return self.layers(features)


class Classifier(Aggregate):
    def __init__(self, model: Module, criterion: Module, optimizer: Optimizer) -> None:
        super().__init__(model)
        self.epoch = 0
        self.criterion = criterion
        self.optimizer = optimizer

    def forward(self, input: Tensor, targets: Tensor) -> tuple[Tensor, Tensor]:
        output = self.network(input)
        return argmax(output, dim=1), self.criterion(output, targets)


def epochs(): ...


compiler = Compiler[Classifier](Context("cpu", backend="eager"))


@compiler.step
def build_model(nn: Module, criterion: Module, optimizer: Optimizer) -> Classifier:
    return Classifier(nn, criterion, optimizer)


@compiler.step
def retrieve_epoch(classifier: Classifier, epoch: int = Depends(epochs)) -> Classifier:
    classifier.epoch = epoch
    return classifier


def test_compiler(monkeypatch):
    nn = MLP(28 * 28, 128, 10)
    criterion = CrossEntropyLoss()
    optimizer = Adam(nn.parameters(), lr=0.01)
    monkeypatch.setitem(compiler.dependency_overrides, epochs, lambda: 10)
    classifier = compiler.compile(nn, criterion, optimizer)
    assert isinstance(classifier, Classifier)
    assert classifier.epoch == 10
    predictions, loss = classifier(zeros(2, 28, 28), tensor([0, 1]))
    assert predictions.shape == (2,)
    assert loss.isfinite().item()


def test_context_is_scoped_to_all_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    default = Context("cpu", backend=None)
    override = Context("cpu", backend="eager")
    pipeline = Compiler[Linear](default)
    events = []

    @pipeline.step
    def build(size: int, context: Context = Depends(current_context)) -> tuple[Linear, int]:
        events.append(context)
        network = Linear(size, size)
        monkeypatch.setattr(network, "compile", lambda *, backend: events.append(backend))
        return network, size

    @pipeline.step
    def restore(network: Linear, size: int) -> Linear:
        assert size == network.in_features
        events.append(current_context())
        return network

    pipeline.compile(size=3, context=override)
    pipeline.compile(2)
    assert events == [override, override, "eager", default, default]
    with pytest.raises(RuntimeError, match="context"):
        current_context()


def test_target_requires_a_model_and_resets_after_failure() -> None:
    pipeline = Compiler[Linear](Context())
    with pytest.raises(TypeError, match="single model"):
        pipeline.compile()
    with pytest.raises(TypeError, match="final step"):
        pipeline.compile("invalid")
    with pytest.raises(RuntimeError, match="context"):
        current_context()


def test_without_context_keeps_user_preparation() -> None:
    pipeline = Compiler[int]()

    @pipeline.step
    def first(value: int) -> int:
        return value + 1

    @pipeline.step
    def second(value: int) -> int:
        return value * 2

    assert pipeline.compile(3) == 8


def test_explicit_multi_device_placement(monkeypatch: pytest.MonkeyPatch) -> None:
    target = Context(devices=["cuda:1", "cuda:0"])
    assert target.device == torch.device("cuda:1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    network = Linear(1, 1)
    placement = Mock(return_value=network)
    monkeypatch.setattr(network, "to", placement)

    class Parallel(Module):
        def __init__(self, module: Module, device_ids: list[int]) -> None:
            super().__init__()
            self.module = module
            self.device_ids = device_ids

    compile_parallel = Mock()
    monkeypatch.setattr(Parallel, "compile", compile_parallel)
    monkeypatch.setattr("torchsystem.context.DataParallel", Parallel)
    result = Compiler[Module](target).compile(network)
    placement.assert_called_once_with(target.device)
    assert isinstance(result, Parallel)
    assert result.module is network
    assert result.device_ids == [1, 0]
    compile_parallel.assert_called_once_with(backend="inductor")


def test_incompatible_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="either"):
        Context("cpu", devices=["cuda:0"])
    with pytest.raises(ValueError, match="nonempty"):
        Context(devices=[])
    with pytest.raises(ValueError, match="distinct"):
        Context(devices=["cuda:0", "cuda:0"])
    with pytest.raises(ValueError, match="explicit CUDA"):
        Context(devices=["cuda:0", "cpu"])
    with pytest.raises(ValueError, match="per process"):
        Context(devices=["cuda:0", "cuda:1"], distributed=True)
    with pytest.raises(ValueError, match="CPU or CUDA"):
        Context("meta", distributed=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="unavailable"):
        Compiler(Context("cuda")).compile(Linear(1, 1))
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    with pytest.raises(ValueError, match="LOCAL_RANK"):
        Context("cuda", distributed=True)
    monkeypatch.setenv("LOCAL_RANK", "2")
    assert Context("cuda", distributed=True).device == torch.device("cuda:2")
    with pytest.raises(RuntimeError, match="process group"):
        Compiler(Context("cpu", distributed=True)).compile(Linear(1, 1))
