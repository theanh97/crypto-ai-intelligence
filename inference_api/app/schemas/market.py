"""Schemas for market analytics endpoint."""

from datetime import datetime

from pydantic import BaseModel, Field

from inference_api.app.schemas.common import (
    AnalysisResult,
    ExplainabilityPayload,
    ModelMetadataPayload,
)


class MarketAnalyzeRequest(BaseModel):
    """Request payload for analyzing CEX/DEX market microstructure."""

    symbol: str = Field(..., examples=["ETH/USDT"])
    features: dict[str, float] | None = Field(
        default=None,
        description="Optional precomputed market features; computed from collector if omitted.",
    )


class MarketAnalyzeResponse(BaseModel):
    """Response payload for market analytics."""

    symbol: str
    timestamp: datetime
    analysis: AnalysisResult
    explainability: ExplainabilityPayload
    model_metadata: ModelMetadataPayload
