import json
import shutil
from datetime import datetime
from pathlib import Path

import joblib

from src.common.config.settings import settings
from src.common.logger.logger import logger


class ModelRegistry:

    def __init__(self):
        self.registry_path = Path(settings.MODEL_REGISTRY_PATH)

        self.current_path = self.registry_path / "current"
        self.archive_path = self.registry_path / "archive"
        self.metadata_path = self.registry_path / "metadata"

    def save_model(self, model, metric: float) -> str:
        version = datetime.now().strftime("%Y%m%d_%H%M%S")

        archive_model_path = (
            self.archive_path / f"model_{version}.pkl"
        )

        current_model_path = (
            self.current_path / "model.pkl"
        )

        logger.info(f"Saving model version: {version}")

        joblib.dump(model, archive_model_path)

        shutil.copy(
            archive_model_path,
            current_model_path
        )

        metadata = {
            "version": version,
            "r2": metric,
            "created_at": datetime.now().isoformat()
        }

        metadata_file = (
            self.metadata_path / "latest.json"
        )

        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=4)

        logger.info("Model saved successfully")

        return version

    def load_model(self):
        model_path = self.current_path / "model.pkl"

        logger.info("Loading current model")

        model = joblib.load(model_path)

        return model
