from logging import getLogger

from src.training import Evaluated, Trained, provider

from examples.checkpoint import save
from torchsystem.services import Consumer

consumer = Consumer(provider=provider)
logger = getLogger(__name__)


@consumer.handler
def bump_epoch(event: Trained):
    event.model.epoch += 1


@consumer.handler
def log_metrics(event: Trained | Evaluated):
    logger.info("-----------------------------------------------------------------")
    logger.info(
        f"{event.model.phase} epoch {event.model.epoch}, "
        f"Average loss: {event.results['loss'].item()}, "
        f"Average accuracy: {event.results['accuracy'].item()}"
    )
    logger.info("-----------------------------------------------------------------")


@consumer.handler
def persist_model(event: Trained):
    save(event.model)
