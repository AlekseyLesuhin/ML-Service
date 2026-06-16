from category_encoders import TargetEncoder

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler

from xgboost import XGBRegressor

from src.common.logger.logger import logger


def train_model(df):
    """
    Train XGBoost model.
    """

    logger.info("Preparing features and target")

    X = df.drop(columns=["price"])
    y = df["price"]

    num_cols = (
        X.select_dtypes(include="number")
        .columns
        .tolist()
    )

    cat_cols = (
        X.select_dtypes(exclude="number")
        .columns
        .tolist()
    )

    te_cols = [
        "cut",
        "color",
        "clarity"
    ]

    logger.info(
        f"Numerical columns: {num_cols}"
    )

    logger.info(
        f"Categorical columns: {cat_cols}"
    )

    num_pipeline = Pipeline(
        [
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    cat_pipeline = Pipeline(
        [
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore"
                )
            )
        ]
    )

    te_pipeline = Pipeline(
        [
            (
                "target_encoder",
                TargetEncoder()
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                num_pipeline,
                num_cols
            ),
            (
                "cat",
                cat_pipeline,
                cat_cols
            ),
            (
                "te",
                te_pipeline,
                te_cols
            )
        ]
    )

    model = XGBRegressor(
        subsample=0.80,
        n_estimators=800,
        min_child_weight=3,
        max_depth=9,
        learning_rate=0.03,
        colsample_bytree=1.00,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        [
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                model
            )
        ]
    )

    logger.info(
        "Performing train-test split"
    )

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )
    )

    logger.info(
        f"Train shape: {X_train.shape}"
    )

    logger.info(
        f"Test shape: {X_test.shape}"
    )

    logger.info(
        "Starting model training"
    )

    pipeline.fit(
        X_train,
        y_train
    )

    logger.info(
        "Model training completed"
    )

    return (
        pipeline,
        X_test,
        y_test
    )


