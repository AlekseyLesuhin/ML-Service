from pydantic import BaseModel


class PredictRequest(BaseModel):
    carat: float
    cut: str
    color: str
    clarity: str
    depth: float
    table: float


class PredictResponse(BaseModel):
    prediction: float
