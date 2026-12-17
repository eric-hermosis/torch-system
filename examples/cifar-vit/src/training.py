from typing import Iterable

from src.classifier import Classifier
from torch import Tensor, inference_mode

from examples.cli import average_training_metrics
from torchsystem.depends import Depends, Provider
from torchsystem.services import Producer, Service, event

provider = Provider()
producer = Producer()
service = Service(provider=provider)


def device() -> str: ...


@service.handler
def train(
    model: Classifier, loader: Iterable[tuple[Tensor, Tensor]], device: str = Depends(device)
) -> None:
    model.train()
    model.metrics.reset()
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        predictions, loss = model.fit(inputs, targets)
        model.metrics.update(loss, predictions, targets)
    results = model.metrics.compute()
    producer.dispatch(Trained(model, average_training_metrics(results), loader))


@service.handler
def evaluate(
    model: Classifier, loader: Iterable[tuple[Tensor, Tensor]], device: str = Depends(device)
) -> None:
    model.eval()
    model.metrics.reset()
    with inference_mode():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            predictions, loss = model.evaluate(inputs, targets)
            model.metrics.update(loss, predictions, targets)
        results = model.metrics.compute()
        producer.dispatch(Evaluated(model, results, loader))


@event
class Trained:
    model: Classifier
    results: dict[str, Tensor]
    loader: Iterable[tuple[Tensor, Tensor]]


@event
class Evaluated:
    model: Classifier
    results: dict[str, Tensor]
    loader: Iterable[tuple[Tensor, Tensor]]
