from logging import getLogger

from src.training import Evaluated, Trained, provider

from examples.checkpoint import save
from examples.cli import is_primary
from torchsystem.services import Consumer

consumer = Consumer(provider=provider)
logger = getLogger(__name__)


@consumer.handler
def bump_epoch(event: Trained):
    event.model.epoch += 1


@consumer.handler
def log_metrics(event: Trained | Evaluated) -> None:
    if not is_primary():
        return
    phase = "train" if event.model.training else "evaluation"
    logger.info("-----------------------------------------------------------------")
    logger.info(
        f"{phase} epoch {event.model.epoch}, "
        f"Average loss: {event.results['loss'].item()}, "
        f"Average accuracy: {event.results['accuracy'].item()}"
    )
    logger.info("-----------------------------------------------------------------")


@consumer.handler
def persist_model(event: Trained) -> None:
    if not is_primary():
        return
    save(event.model)
