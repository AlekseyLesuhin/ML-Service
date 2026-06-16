from fastapi import APIRouter
from fastapi import HTTPException

from src.common.logger.logger import logger 
from src.common.schemas.predict import (
    PredictRequest,
    PredictResponse
)

from src.inference.services.model_service import (
    ModelService
)

router = APIRouter()

model_service = ModelService()


@router.get("/health")
def health_check():

    return {
        "status": "ok"
    }


@router.post(
    "/predict",
    response_model=PredictResponse
)
def predict(
    request: PredictRequest
):

    try:

        prediction = model_service.predict(
            request.model_dump()
        )

        return PredictResponse(
            prediction=prediction
        )

    except Exception as e:

        logger.exception(
            "Prediction error"
        )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


@router.post("/reload-model")
def reload_model():

    try:

        model_service.reload_model()

        return {
            "message":
            "Model reloaded successfully"
        }

    except Exception as e:

        logger.exception(
            "Reload model error"
        )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
