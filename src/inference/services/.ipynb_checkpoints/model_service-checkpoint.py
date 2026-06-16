import pandas as pd

from src.common.logger.logger import logger
from src.common.preprocessing.preprocess import preprocess_data
from src.registry.manager import ModelRegistry


class ModelService:

    def __init__(self):

        self.registry = ModelRegistry()

        self.model = None

        self.load_model()

    def load_model(self):

        logger.info(
            "Loading model from registry"
        )

        self.model = self.registry.load_model()

        logger.info(
            "Model loaded successfully"
        )

    def reload_model(self):

        logger.info(
            "Reloading model"
        )

        self.load_model()

    def predict(
        self,
        data: dict
    ) -> float:

        if self.model is None:

            raise RuntimeError(
                "Model is not loaded"
            )

        df = pd.DataFrame(
            [data]
        )

        df = preprocess_data(df)

        prediction = self.model.predict(df)

        return float(
            prediction[0]
        )
