"""Deterministic rule engine combining ML scores with domain guardrails."""

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class RuleThresholds:
    """Configurable thresholds for deterministic risk rules."""

    anomaly_score_high: float = 0.80
    anomaly_score_medium: float = 0.55
    whale_tx_usd: float = 100_000.0
    dormant_days_threshold: float = 180.0
    dormant_min_tx_usd: float = 50_000.0
    large_cex_inflow_usd: float = 500_000.0
    cex_inflow_ratio_threshold: float = 0.80
    extreme_slippage_bps: float = 300.0
    wash_trading_tx_count_24h: float = 100.0
    wash_trading_max_hold_days: float = 0.05


@dataclass(frozen=True)
class RuleEvaluationResult:
    """Output of the deterministic rule engine."""

    triggered_rules: list[str]
    risk_level: str
    is_anomaly: bool


class DeterministicRuleEngine:
    """Applies domain guardrails on top of ML anomaly scores and features."""

    def __init__(self, thresholds: RuleThresholds | None = None) -> None:
        self._t = thresholds or RuleThresholds()

    def evaluate_wallet(
        self,
        features: Mapping[str, float],
        anomaly_score: float,
        is_known_exchange: bool = False,
    ) -> RuleEvaluationResult:
        """Evaluate wallet features and ML anomaly score against guardrails."""
        triggered: list[str] = []

        tx_value_usd = float(features.get("tx_value_usd", 0.0))
        dormant_days = float(features.get("dormant_days", 0.0))
        cex_inflow_ratio = float(features.get("cex_inflow_ratio_24h", 0.0))
        dex_slippage_bps = float(features.get("dex_slippage_bps", 0.0))
        tx_count_24h = float(features.get("tx_count_24h", 0.0))
        holding_days = float(features.get("holding_period_avg_days", 1.0))

        high_anomaly_whale = (
            anomaly_score > self._t.anomaly_score_high
            and tx_value_usd > self._t.whale_tx_usd
            and not is_known_exchange
        )
        if high_anomaly_whale:
            triggered.append("HIGH_ANOMALY_WHALE_TX (> $100k & score > 0.80)")

        if (
            dormant_days > self._t.dormant_days_threshold
            and tx_value_usd > self._t.dormant_min_tx_usd
        ):
            triggered.append("DORMANT_WALLET_ACTIVATION (> 180 days)")

        if (
            cex_inflow_ratio >= self._t.cex_inflow_ratio_threshold
            and tx_value_usd > self._t.large_cex_inflow_usd
            and not is_known_exchange
        ):
            triggered.append("LARGE_CEX_INFLOW (> $500k)")

        if dex_slippage_bps > self._t.extreme_slippage_bps:
            triggered.append("EXTREME_DEX_SLIPPAGE (> 300 bps)")

        if (
            tx_count_24h > self._t.wash_trading_tx_count_24h
            and holding_days < self._t.wash_trading_max_hold_days
        ):
            triggered.append("WASH_TRADING_SUSPECT (> 100 txs/24h & short hold)")

        # Determine final risk level and anomaly flag
        if len(triggered) >= 2 and anomaly_score >= self._t.anomaly_score_high:
            risk_level = "CRITICAL"
        elif (
            high_anomaly_whale
            or len(triggered) >= 2
            or (anomaly_score >= self._t.anomaly_score_high and not is_known_exchange)
        ):
            risk_level = "HIGH"
        elif triggered or anomaly_score >= self._t.anomaly_score_medium:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        is_anomaly = bool(
            risk_level in {"HIGH", "CRITICAL"} or anomaly_score >= self._t.anomaly_score_medium
        )
        return RuleEvaluationResult(
            triggered_rules=triggered,
            risk_level=risk_level,
            is_anomaly=is_anomaly,
        )

    def evaluate_market(
        self,
        features: Mapping[str, float],
        anomaly_score: float,
    ) -> RuleEvaluationResult:
        """Evaluate market microstructure features against liquidity/volatility guardrails."""
        triggered: list[str] = []
        spread_pct = float(features.get("cex_dex_spread_pct", 0.0))
        vol_z = float(features.get("volume_spike_zscore", 0.0))
        liq_change = float(features.get("liquidity_depth_change_pct", 0.0))

        if spread_pct > 1.5:
            triggered.append("CEX_DEX_PRICE_DIVERGENCE (> 1.5%)")
        if vol_z > 3.0:
            triggered.append("ABNORMAL_VOLUME_SPIKE (z-score > 3.0)")
        if liq_change < -25.0:
            triggered.append("SHARP_LIQUIDITY_DROP (< -25%)")

        if len(triggered) >= 2:
            risk_level = "HIGH"
        elif triggered or anomaly_score >= self._t.anomaly_score_medium:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        return RuleEvaluationResult(
            triggered_rules=triggered,
            risk_level=risk_level,
            is_anomaly=risk_level in {"MEDIUM", "HIGH", "CRITICAL"},
        )
