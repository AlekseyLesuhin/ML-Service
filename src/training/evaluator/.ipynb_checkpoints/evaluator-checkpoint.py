from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.common.logger.logger import logger


def evaluate_model(
    model,
    X_test,
    y_test
) -> dict:
    """
    Evaluate trained model.
    """

    logger.info(
        "Starting model evaluation"
    )

    predictions = model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
        #squared=False
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    metrics = {
        "mae": float(mae),
        "mse": float(mse),
        "r2": float(r2)
    }

    logger.info(
        f"MAE: {mae:.4f}"
    )

    logger.info(
        f"MSE: {mse:.4f}"
    )

    logger.info(
        f"R2: {r2:.4f}"
    )

    logger.info(
        "Model evaluation completed"
    )

    return metrics
