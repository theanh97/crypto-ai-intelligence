"""Schemas for predictive signal endpoint."""

from datetime import datetime

from pydantic import BaseModel, Field

from inference_api.app.schemas.common import ModelMetadataPayload


class SignalPredictionRequest(BaseModel):
    """Request payload for direct signal classification."""

    entity_id: str = Field(..., examples=["0x71C7656EC7ab88b098defB751B7401B5f6d8976F"])
    chain: str = Field(default="ethereum")
    features: dict[str, float]


class SignalPredictionResponse(BaseModel):
    """Response payload containing signal probabilities."""

    entity_id: str
    chain: str
    timestamp: datetime
    predicted_signal: str
    signal_confidence: float = Field(..., ge=0.0, le=1.0)
    probabilities: dict[str, float]
    model_metadata: ModelMetadataPayload
