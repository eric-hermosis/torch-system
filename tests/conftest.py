from logging import getLogger
from os import makedirs, path
from shutil import rmtree

from pytest import fixture

logger = getLogger(__name__)


@fixture(scope="session")
def directory():
    if not path.exists("data/test"):
        makedirs("data/test")
    yield
    try:
        rmtree("data/test")
    except PermissionError:
        logger.warning("Could not remove data directory")
