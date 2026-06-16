import pandas as pd

from src.common.logger.logger import logger


DROP_COLUMNS = [
    "Unnamed: 0",
    "x",
    "y",
    "z"
]


def preprocess_data(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Common preprocessing pipeline
    for training and inference.
    """

    logger.info("Starting preprocessing")

    processed_df = df.copy()

    logger.info(
        f"Initial dataframe shape: "
        f"{processed_df.shape}"
    )

    processed_df.drop(
        columns=["Unnamed: 0","x","y","z"],
        inplace=True,
        errors="ignore"
    )

    logger.info(
        f"Shape after column dropping: "
        f"{processed_df.shape}"
    )

    processed_df.fillna(
        0,
        inplace=True
    )

    logger.info(
        "Missing values processed"
    )

    logger.info(
        "Preprocessing completed"
    )

    return processed_df
