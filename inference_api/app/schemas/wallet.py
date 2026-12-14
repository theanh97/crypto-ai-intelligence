"""Schemas for wallet intelligence analysis endpoint."""

from datetime import datetime

from pydantic import BaseModel, Field

from inference_api.app.schemas.common import (
    AnalysisResult,
    ExplainabilityPayload,
    ModelMetadataPayload,
)


class WalletAnalyzeRequest(BaseModel):
    """Request payload for analyzing an on-chain wallet."""

    wallet_address: str = Field(
        ..., min_length=4, examples=["0x71C7656EC7ab88b098defB751B7401B5f6d8976F"]
    )
    chain: str = Field(default="ethereum", examples=["ethereum"])
    is_known_exchange: bool = False
    features: dict[str, float] | None = Field(
        default=None,
        description="Optional precomputed feature vector; fetched from cache/collector if omitted.",
    )


class WalletAnalyzeResponse(BaseModel):
    """Response payload matching the platform API contract."""

    wallet_address: str
    chain: str
    timestamp: datetime
    analysis: AnalysisResult
    explainability: ExplainabilityPayload
    model_metadata: ModelMetadataPayload
