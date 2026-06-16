from fastapi import FastAPI

from src.common.logger.logger import logger
from src.inference.api.routers import router


app = FastAPI(
    title="Diamonds Price Prediction Service",
    version="1.0.0"
)


app.include_router(router)


logger.info(
    "Inference service started"
)
