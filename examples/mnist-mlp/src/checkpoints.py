from dataclasses import dataclass

from src.training import Evaluated, Trained, provider

from examples.checkpoint import save
from torchsystem.services import Consumer, Publisher

consumer = Consumer(provider=provider)


@consumer.handler
def bump_epoch(event: Trained):
    event.model.epoch += 1


@consumer.handler
def print_metrics(event: Trained | Evaluated):
    print("-----------------------------------------------------------------")
    print(
        f"{event.model.phase} epoch {event.model.epoch}, Average loss: {event.results['loss'].item()}, "
    )
    print("-----------------------------------------------------------------")


@consumer.handler
def persist_model(event: Trained):
    save(event.model)


publisher = Publisher()


@dataclass
class Metric:
    name: str
    value: float


@consumer.handler
def deliver_metrics(event: Trained | Evaluated):
    for name, value in event.results.items():
        publisher.publish(
            Metric(
                name=name,
                value=value.item(),
            ),
            "metrics",
        )
