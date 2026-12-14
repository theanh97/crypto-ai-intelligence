"""Market microstructure analytics endpoint."""

from fastapi import APIRouter, Request

from inference_api.app.schemas.market import MarketAnalyzeRequest, MarketAnalyzeResponse

router = APIRouter(prefix="/market", tags=["Market Analytics"])


@router.post("/analyze", response_model=MarketAnalyzeResponse)
async def analyze_market(payload: MarketAnalyzeRequest, request: Request) -> MarketAnalyzeResponse:
    """Analyze CEX/DEX spread, volume spikes, and liquidity depth."""
    engine = request.app.state.hybrid_engine
    return engine.analyze_market(payload)
