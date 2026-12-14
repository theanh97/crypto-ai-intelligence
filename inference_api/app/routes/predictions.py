"""Predictive signal classification endpoint."""

from fastapi import APIRouter, Request

from inference_api.app.schemas.prediction import SignalPredictionRequest, SignalPredictionResponse

router = APIRouter(prefix="/predictions", tags=["Predictive Signals"])


@router.post("/signal", response_model=SignalPredictionResponse)
async def predict_signal(
    payload: SignalPredictionRequest, request: Request
) -> SignalPredictionResponse:
    """Classify market/wallet signal probabilities from a feature vector."""
    engine = request.app.state.hybrid_engine
    return engine.predict_signal(payload)
