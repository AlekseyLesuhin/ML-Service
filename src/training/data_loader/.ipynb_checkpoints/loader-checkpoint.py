from pathlib import Path

import pandas as pd

from src.common.logger.logger import logger


def load_data(data_path: str) -> pd.DataFrame:
    """
    Load dataset from csv file.
    """

    logger.info(f"Loading data from {data_path}")

    df = pd.read_csv(data_path)

    logger.info(
        f"Dataset loaded successfully. Shape={df.shape}"
    )

    return df
