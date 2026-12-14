"""Shared Pydantic response schemas for intelligence endpoints."""

from pydantic import BaseModel, Field


class AnalysisResult(BaseModel):
    """Core ML + Rule Engine risk and signal output."""

    is_anomaly: bool
    anomaly_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    predicted_signal: str
    signal_confidence: float = Field(..., ge=0.0, le=1.0)


class FactorItem(BaseModel):
    """Single top-contributing ML feature explanation."""

    feature: str
    impact: str
    description: str


class ExplainabilityPayload(BaseModel):
    """Explainable AI payload with human-readable English summary."""

    summary: str
    triggered_rules: list[str]
    top_ml_factors: list[FactorItem]


class ModelMetadataPayload(BaseModel):
    """Active model versions used to produce the response."""

    anomaly_model: str
    classifier_model: str
