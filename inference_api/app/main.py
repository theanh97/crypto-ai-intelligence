"""FastAPI application entry point for the Crypto AI Intelligence service."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from data_pipeline.db.redis_cache import FeatureCache
from inference_api.app.config import get_inference_settings
from inference_api.app.routes import market_analytics, predictions, wallet_intelligence
from inference_api.app.services.hybrid_engine import HybridIntelligenceEngine
from inference_api.app.services.onnx_runner import OnnxModelRunner

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ONNX models and initialize Redis cache on startup."""
    settings = get_inference_settings()
    logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))

    runner = OnnxModelRunner(
        model_dir=settings.model_dir,
        anomaly_model_filename=settings.anomaly_model_filename,
        classifier_model_filename=settings.classifier_model_filename,
        metadata_filename=settings.metadata_filename,
    )
    runner.load()

    cache = FeatureCache(
        redis_url=settings.redis_url,
        ttl_seconds=settings.feature_cache_ttl_seconds,
    )
    engine = HybridIntelligenceEngine(
        runner=runner,
        cache=cache,
        use_mock_providers=settings.use_mock_providers,
    )

    app.state.onnx_runner = runner
    app.state.feature_cache = cache
    app.state.hybrid_engine = engine
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="Crypto AI Intelligence API",
        description=(
            "ONNX-accelerated anomaly detection, predictive signals, and XAI for crypto markets."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_latency_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Inference-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    app.include_router(wallet_intelligence.router, prefix="/api/v1/intelligence")
    app.include_router(market_analytics.router, prefix="/api/v1/intelligence")
    app.include_router(predictions.router, prefix="/api/v1/intelligence")

    @app.get("/health", tags=["Health"])
    async def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    @app.get("/ready", tags=["Health"])
    async def ready(request: Request) -> dict[str, bool | str]:
        """Readiness probe reporting ONNX model and cache status."""
        runner: OnnxModelRunner = request.app.state.onnx_runner
        cache: FeatureCache = request.app.state.feature_cache
        return {
            "status": "ready" if runner.is_ready else "degraded",
            "onnx_loaded": runner.is_ready,
            "redis_connected": cache.ping(),
        }

    return app


app = create_app()
