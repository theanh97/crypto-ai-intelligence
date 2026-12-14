"""Hybrid intelligence orchestrator combining Cache, ONNX, Rules, and XAI."""

import logging
from datetime import UTC, datetime

from data_pipeline.collectors.market_collector import MarketCollector
from data_pipeline.collectors.onchain_collector import OnchainCollector
from data_pipeline.db.redis_cache import FeatureCache
from data_pipeline.features.market_features import compute_market_features
from data_pipeline.features.wallet_features import compute_wallet_features
from inference_api.app.schemas.common import (
    AnalysisResult,
    ExplainabilityPayload,
    FactorItem,
    ModelMetadataPayload,
)
from inference_api.app.schemas.market import MarketAnalyzeRequest, MarketAnalyzeResponse
from inference_api.app.schemas.prediction import SignalPredictionRequest, SignalPredictionResponse
from inference_api.app.schemas.wallet import WalletAnalyzeRequest, WalletAnalyzeResponse
from inference_api.app.services.onnx_runner import OnnxModelRunner
from ml_core.explainability.explainer import IntelligenceExplainer
from ml_core.rules.deterministic_rules import DeterministicRuleEngine

logger = logging.getLogger(__name__)


class HybridIntelligenceEngine:
    """Executes the full Cache -> ONNX -> Rule Engine -> XAI pipeline."""

    def __init__(
        self,
        runner: OnnxModelRunner,
        cache: FeatureCache,
        use_mock_providers: bool = True,
    ) -> None:
        self._runner = runner
        self._cache = cache
        self._rules = DeterministicRuleEngine()
        self._explainer = IntelligenceExplainer(
            feature_stats=runner.metadata.get("feature_stats", {})
        )
        self._onchain = OnchainCollector(use_mock=use_mock_providers)
        self._market = MarketCollector(use_mock=use_mock_providers)

    def analyze_wallet(self, req: WalletAnalyzeRequest) -> WalletAnalyzeResponse:
        """Analyze an on-chain wallet using cached/computed features, ONNX, rules, and XAI."""
        now = datetime.now(UTC)
        features = req.features
        if features is None:
            cache_key = FeatureCache.wallet_key(req.chain, req.wallet_address)
            features = self._cache.get_features(cache_key)
            if features is None:
                txs = self._onchain.fetch_wallet_transactions(req.wallet_address, chain=req.chain)
                features = compute_wallet_features(txs, req.wallet_address, reference_time=now)
                self._cache.set_features(cache_key, features)

        anomaly_score, predicted_signal, signal_confidence, _ = self._runner.predict_wallet(
            features
        )
        rule_res = self._rules.evaluate_wallet(
            features=features,
            anomaly_score=anomaly_score,
            is_known_exchange=req.is_known_exchange,
        )
        xai_res = self._explainer.explain_wallet(
            features=features,
            anomaly_score=anomaly_score,
            risk_level=rule_res.risk_level,
            triggered_rules=rule_res.triggered_rules,
            predicted_signal=predicted_signal,
        )

        return WalletAnalyzeResponse(
            wallet_address=req.wallet_address,
            chain=req.chain.lower(),
            timestamp=now,
            analysis=AnalysisResult(
                is_anomaly=rule_res.is_anomaly,
                anomaly_score=anomaly_score,
                risk_level=rule_res.risk_level,
                predicted_signal=predicted_signal,
                signal_confidence=signal_confidence,
            ),
            explainability=ExplainabilityPayload(
                summary=xai_res.summary,
                triggered_rules=xai_res.triggered_rules,
                top_ml_factors=[
                    FactorItem(
                        feature=f.feature,
                        impact=f.impact,
                        description=f.description,
                    )
                    for f in xai_res.top_ml_factors
                ],
            ),
            model_metadata=ModelMetadataPayload(
                anomaly_model=self._runner.anomaly_model_name,
                classifier_model=self._runner.classifier_model_name,
            ),
        )

    def analyze_market(self, req: MarketAnalyzeRequest) -> MarketAnalyzeResponse:
        """Analyze CEX/DEX market microstructure for anomalies and liquidity risk."""
        now = datetime.now(UTC)
        features = req.features
        if features is None:
            cache_key = FeatureCache.market_key(req.symbol)
            features = self._cache.get_features(cache_key)
            if features is None:
                snapshots = self._market.fetch_market_history(symbol=req.symbol)
                features = compute_market_features(snapshots)
                self._cache.set_features(cache_key, features)

        spread = abs(float(features.get("cex_dex_spread_pct", 0.0)))
        vol_z = abs(float(features.get("volume_spike_zscore", 0.0)))
        liq_drop = max(0.0, -float(features.get("liquidity_depth_change_pct", 0.0))) / 25.0
        raw_intensity = 0.45 * spread + 0.35 * vol_z + 0.5 * liq_drop
        anomaly_score = round(float(min(0.99, max(0.01, raw_intensity / (1.0 + raw_intensity)))), 4)

        rule_res = self._rules.evaluate_market(features=features, anomaly_score=anomaly_score)
        predicted_signal = "LIQUIDITY_RISK" if rule_res.risk_level == "HIGH" else "NORMAL"
        signal_confidence = round(max(anomaly_score, 1.0 - anomaly_score), 4)
        xai_res = self._explainer.explain_market(
            features=features,
            risk_level=rule_res.risk_level,
            triggered_rules=rule_res.triggered_rules,
        )

        return MarketAnalyzeResponse(
            symbol=req.symbol.upper(),
            timestamp=now,
            analysis=AnalysisResult(
                is_anomaly=rule_res.is_anomaly,
                anomaly_score=anomaly_score,
                risk_level=rule_res.risk_level,
                predicted_signal=predicted_signal,
                signal_confidence=signal_confidence,
            ),
            explainability=ExplainabilityPayload(
                summary=xai_res.summary,
                triggered_rules=xai_res.triggered_rules,
                top_ml_factors=[
                    FactorItem(
                        feature=f.feature,
                        impact=f.impact,
                        description=f.description,
                    )
                    for f in xai_res.top_ml_factors
                ],
            ),
            model_metadata=ModelMetadataPayload(
                anomaly_model=self._runner.anomaly_model_name,
                classifier_model=self._runner.classifier_model_name,
            ),
        )

    def predict_signal(self, req: SignalPredictionRequest) -> SignalPredictionResponse:
        """Run predictive signal classification directly on a feature vector."""
        now = datetime.now(UTC)
        _, predicted_signal, signal_confidence, probabilities = self._runner.predict_wallet(
            req.features
        )
        return SignalPredictionResponse(
            entity_id=req.entity_id,
            chain=req.chain.lower(),
            timestamp=now,
            predicted_signal=predicted_signal,
            signal_confidence=signal_confidence,
            probabilities=probabilities,
            model_metadata=ModelMetadataPayload(
                anomaly_model=self._runner.anomaly_model_name,
                classifier_model=self._runner.classifier_model_name,
            ),
        )
