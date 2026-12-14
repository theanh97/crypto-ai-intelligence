"""Unit tests for English XAI explanation generation."""

from ml_core.explainability.explainer import IntelligenceExplainer


def test_explainer_outputs_english_top_factors_and_summary() -> None:
    explainer = IntelligenceExplainer(
        feature_stats={
            "tx_value_zscore_30d": {"mean": 0.0, "std": 1.0},
            "cex_inflow_ratio_24h": {"mean": 0.15, "std": 0.1},
            "dormant_days": {"mean": 7.0, "std": 5.0},
        }
    )
    result = explainer.explain_wallet(
        features={
            "tx_value_zscore_30d": 6.2,
            "cex_inflow_ratio_24h": 0.95,
            "dormant_days": 210.0,
        },
        anomaly_score=0.91,
        risk_level="CRITICAL",
        triggered_rules=["DORMANT_WALLET_ACTIVATION (> 180 days)", "LARGE_CEX_INFLOW (> $500k)"],
        predicted_signal="POTENTIAL_SELL_PRESSURE",
    )

    assert len(result.top_ml_factors) == 3
    assert "whale wallet" in result.summary.lower()
    for factor in result.top_ml_factors:
        assert factor.description.isascii()
