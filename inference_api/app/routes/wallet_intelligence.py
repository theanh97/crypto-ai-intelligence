"""Wallet intelligence analysis endpoint."""

from fastapi import APIRouter, Request

from inference_api.app.schemas.wallet import WalletAnalyzeRequest, WalletAnalyzeResponse

router = APIRouter(prefix="/wallet", tags=["Wallet Intelligence"])


@router.post("/analyze", response_model=WalletAnalyzeResponse)
async def analyze_wallet(payload: WalletAnalyzeRequest, request: Request) -> WalletAnalyzeResponse:
    """Analyze an on-chain wallet for anomalies, risk level, and XAI reasons."""
    engine = request.app.state.hybrid_engine
    return engine.analyze_wallet(payload)
