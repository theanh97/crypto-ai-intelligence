"""Unit tests for the deterministic rule engine."""

from ml_core.rules.deterministic_rules import DeterministicRuleEngine


def test_high_risk_dormant_whale_triggers_multiple_rules() -> None:
    engine = DeterministicRuleEngine()
    res = engine.evaluate_wallet(
        features={
            "tx_value_usd": 750_000.0,
            "dormant_days": 220.0,
            "cex_inflow_ratio_24h": 0.95,
            "dex_slippage_bps": 12.0,
            "tx_count_24h": 1.0,
            "holding_period_avg_days": 220.0,
        },
        anomaly_score=0.91,
        is_known_exchange=False,
    )
    assert res.is_anomaly is True
    assert res.risk_level == "CRITICAL"
    assert any("DORMANT_WALLET_ACTIVATION" in r for r in res.triggered_rules)
    assert any("LARGE_CEX_INFLOW" in r for r in res.triggered_rules)


def test_known_exchange_wallet_suppresses_whale_false_positive() -> None:
    engine = DeterministicRuleEngine()
    res = engine.evaluate_wallet(
        features={
            "tx_value_usd": 900_000.0,
            "dormant_days": 0.1,
            "cex_inflow_ratio_24h": 0.9,
            "dex_slippage_bps": 5.0,
            "tx_count_24h": 50.0,
            "holding_period_avg_days": 1.0,
        },
        anomaly_score=0.88,
        is_known_exchange=True,
    )
    assert not any("HIGH_ANOMALY_WHALE_TX" in r for r in res.triggered_rules)
    assert res.risk_level == "MEDIUM"
