from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    MODEL_NAME: str
    MODEL_VERSION: str

    MODEL_REGISTRY_PATH: str

    METRIC_THRESHOLD: float

    LOG_LEVEL: str

    INFERENCE_HOST: str
    INFERENCE_PORT: int
    INFERENCE_URL: str

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8"
    )


settings = Settings()
