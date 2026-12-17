from dataclasses import dataclass

from src.training import Evaluated, Trained, provider

from examples.checkpoint import save
from examples.cli import is_primary
from torchsystem.services import Consumer, Publisher

consumer = Consumer(provider=provider)


@consumer.handler
def bump_epoch(event: Trained):
    event.model.epoch += 1


@consumer.handler
def print_metrics(event: Trained | Evaluated) -> None:
    if not is_primary():
        return
    phase = "train" if event.model.training else "evaluation"
    print("-----------------------------------------------------------------")
    print(f"{phase} epoch {event.model.epoch}, Average loss: {event.results['loss'].item()}, ")
    print("-----------------------------------------------------------------")


@consumer.handler
def persist_model(event: Trained) -> None:
    if not is_primary():
        return
    save(event.model)


publisher = Publisher()


@dataclass
class Metric:
    name: str
    value: float


@consumer.handler
def deliver_metrics(event: Trained | Evaluated) -> None:
    if not is_primary():
        return
    for name, value in event.results.items():
        publisher.publish(
            Metric(
                name=name,
                value=value.item(),
            ),
            "metrics",
        )
