from src.common.preprocessing.preprocess import preprocess_data

from src.training.data_loader.loader import load_data
from src.training.deploy.deploy import deploy_model
from src.training.evaluator.evaluator import evaluate_model
from src.training.trainer.trainer import train_model
from src.training.validator.validator import validate_model

from src.common.logger.logger import logger


def main():

    logger.info("Training pipeline started")

    df = load_data("data/diamonds.csv")

    df = preprocess_data(df)

    model, X_test, y_test = train_model(df)

    metrics = evaluate_model(
        model,
        X_test,
        y_test
    )

    if validate_model(metrics):

        deploy_model(
            model,
            metrics
        )

    else:

        logger.warning(
            "Model deployment skipped"
        )


if __name__ == "__main__":
    main()
