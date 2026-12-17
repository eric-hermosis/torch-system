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


@event
class Trained:
    model: Classifier
    results: dict[str, Tensor]


@event
class Evaluated:
    model: Classifier
    results: dict[str, Tensor]


def average_loss(step, loader, device):
    total = 0
    count = 0
    for inputs, targets in loader:
        loss = step(inputs.to(device), targets.to(device))
        total = total + loss.detach() * len(targets)
        count += len(targets)
    if not count:
        raise ValueError("Cannot compute loss from an empty loader")
    return total / count


@service.handler
def train(
    model: Classifier, loader: Iterable[tuple[Tensor, Tensor]], device: str = Depends(device)
) -> None:
    model.train()
    loss = average_loss(model.fit, loader, device)
    producer.dispatch(Trained(model, average_training_metrics({"loss": loss})))


@service.handler
def evaluate(
    model: Classifier, loader: Iterable[tuple[Tensor, Tensor]], device: str = Depends(device)
) -> None:
    model.eval()
    with inference_mode():
        loss = average_loss(model.evaluate, loader, device)
    producer.dispatch(Evaluated(model, {"loss": loss}))
