from src.common.logger.logger import logger
from src.registry.manager import ModelRegistry

import httpx

from src.common.config.settings import settings


def deploy_model(
    model,
    metrics: dict
) -> str:
    """
    Deploy model to registry.
    """

    logger.info(
        "Starting model deployment"
    )

    registry = ModelRegistry()

    version = registry.save_model(
        model=model,
        metric=metrics["r2"]
    )

    try:

        logger.info(
            "Sending reload request to inference service"
        )

        response = httpx.post(
            f"{settings.INFERENCE_URL}/reload-model",
            timeout=10.0
        )

        response.raise_for_status()

        logger.info(
            "Inference service successfully reloaded model"
        )

    except Exception as e:

        logger.error(
            f"Failed to reload inference model: {e}"
        )

    logger.info(
        f"Model version {version} "
        f"successfully deployed"
    )

    return version

