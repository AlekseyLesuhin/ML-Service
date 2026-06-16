from src.common.config.settings import settings
from src.common.logger.logger import logger


def validate_model(metrics: dict) -> bool:
    """
    Validate model metrics before deployment.
    """

    r2 = metrics["r2"]

    logger.info(
        f"Validation started. "
        f"R2={r2:.4f}"
    )

    if r2 >= settings.METRIC_THRESHOLD:

        logger.info(
            "Model validation passed"
        )

        return True

    logger.warning(
        "Model validation failed"
    )

    return False
