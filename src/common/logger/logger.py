import sys

from loguru import logger

from src.common.config.settings import settings


logger.remove()

logger.add(
    sys.stdout,
    level=settings.LOG_LEVEL,
    format="{time} | {level} | {message}"
)
