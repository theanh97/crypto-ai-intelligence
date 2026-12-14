"""Explainability module mapping feature attributions to English trader explanations."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class FactorExplanation:
    """Single top-contributing ML feature explanation."""

    feature: str
    impact: str
    description: str


@dataclass(frozen=True)
class ExplanationResult:
    """Complete XAI payload for API responses."""

    summary: str
    triggered_rules: list[str]
    top_ml_factors: list[FactorExplanation]


class IntelligenceExplainer:
    """Generates English natural-language explanations from feature deviations and rules."""

    def __init__(self, feature_stats: Mapping[str, Mapping[str, float]] | None = None) -> None:
        self._feature_stats = feature_stats or {}

    def explain_wallet(
        self,
        features: Mapping[str, float],
        anomaly_score: float,
        risk_level: str,
        triggered_rules: Sequence[str],
        predicted_signal: str,
    ) -> ExplanationResult:
        """Compute top-3 contributing factors and generate an English summary."""
        contributions: list[tuple[str, float]] = []
        for feat_name, value in features.items():
            stats = self._feature_stats.get(feat_name)
            if stats:
                mean = float(stats.get("mean", 0.0))
                std = max(float(stats.get("std", 1.0)), 1e-6)
                z_dev = (float(value) - mean) / std
            else:
                z_dev = float(value) if feat_name == "tx_value_zscore_30d" else 0.0
            # Scale contribution into a bounded SHAP-like display magnitude
            impact_val = max(-0.99, min(0.99, z_dev * 0.1))
            contributions.append((feat_name, impact_val))

        contributions.sort(key=lambda item: abs(item[1]), reverse=True)
        top_factors = [
            FactorExplanation(
                feature=name,
                impact=f"{val:+.2f}",
                description=self._describe_wallet_feature(name, float(features.get(name, 0.0))),
            )
            for name, val in contributions[:3]
        ]

        summary = self._build_wallet_summary(
            anomaly_score=anomaly_score,
            risk_level=risk_level,
            triggered_rules=triggered_rules,
            predicted_signal=predicted_signal,
            features=features,
        )
        return ExplanationResult(
            summary=summary,
            triggered_rules=list(triggered_rules),
            top_ml_factors=top_factors,
        )

    def explain_market(
        self,
        features: Mapping[str, float],
        risk_level: str,
        triggered_rules: Sequence[str],
    ) -> ExplanationResult:
        """Generate English explanation for market analytics."""
        candidates = [
            ("cex_dex_spread_pct", float(features.get("cex_dex_spread_pct", 0.0)) * 0.25),
            ("volume_spike_zscore", float(features.get("volume_spike_zscore", 0.0)) * 0.15),
            (
                "liquidity_depth_change_pct",
                -float(features.get("liquidity_depth_change_pct", 0.0)) * 0.015,
            ),
            ("volatility_1h", float(features.get("volatility_1h", 0.0)) * 0.12),
        ]
        candidates.sort(key=lambda item: abs(item[1]), reverse=True)

        top_factors = [
            FactorExplanation(
                feature=name,
                impact=f"{max(-0.99, min(0.99, score)):+.2f}",
                description=self._describe_market_feature(name, float(features.get(name, 0.0))),
            )
            for name, score in candidates[:3]
        ]

        if risk_level in {"HIGH", "CRITICAL"}:
            summary = (
                "Elevated market microstructure risk detected across CEX/DEX feeds "
                "with significant liquidity or volume divergence."
            )
        elif triggered_rules:
            summary = (
                "Moderate market anomaly observed; monitor spread and liquidity depth closely."
            )
        else:
            summary = (
                "Market microstructure and liquidity metrics are within normal operating bounds."
            )

        return ExplanationResult(
            summary=summary,
            triggered_rules=list(triggered_rules),
            top_ml_factors=top_factors,
        )

    @staticmethod
    def _describe_wallet_feature(feature: str, value: float) -> str:
        """Map wallet feature name and value to a concise English sentence."""
        if feature == "tx_value_zscore_30d":
            return (
                f"Transaction value deviates by {value:.1f} standard deviations "
                "from the 30-day baseline."
            )
        if feature == "cex_inflow_ratio_24h":
            pct = min(100.0, max(0.0, value * 100.0))
            return (
                f"{pct:.0f}% of 24-hour token volume was directed toward known CEX deposit wallets."
            )
        if feature == "cex_outflow_ratio_24h":
            pct = min(100.0, max(0.0, value * 100.0))
            return f"{pct:.0f}% of 24-hour volume reflects withdrawals from centralized exchanges."
        if feature == "dormant_days":
            return f"Wallet was inactive for {value:.0f} days prior to this transaction."
        if feature == "tx_value_usd":
            return f"Observed transaction value is ${value:,.2f} USD."
        if feature == "dex_slippage_bps":
            return f"Observed DEX execution slippage is {value:.0f} bps."
        if feature == "gas_price_ratio_network_avg":
            return f"Gas price is {value:.2f}x the network average."
        if feature == "tx_count_24h":
            return f"Wallet executed {value:.0f} transactions in the last 24 hours."
        return f"Feature {feature} recorded a value of {value:.2f}."

    @staticmethod
    def _describe_market_feature(feature: str, value: float) -> str:
        """Map market feature name and value to a concise English sentence."""
        if feature == "cex_dex_spread_pct":
            return f"CEX-DEX price spread is {value:.2f}%."
        if feature == "volume_spike_zscore":
            return f"Trading volume z-score is {value:.2f} relative to recent hourly history."
        if feature == "liquidity_depth_change_pct":
            return f"Orderbook/pool liquidity depth changed by {value:+.2f}% over 24 hours."
        if feature == "volatility_1h":
            return f"1-hour realized return magnitude is {value:.2f}%."
        return f"Market feature {feature} recorded a value of {value:.2f}."

    @staticmethod
    def _build_wallet_summary(
        anomaly_score: float,
        risk_level: str,
        triggered_rules: Sequence[str],
        predicted_signal: str,
        features: Mapping[str, float],
    ) -> str:
        """Build a clear English summary for wallet analysis."""
        dormant = float(features.get("dormant_days", 0.0))
        cex_inflow = float(features.get("cex_inflow_ratio_24h", 0.0))

        if (
            any(r.startswith("DORMANT_WALLET_ACTIVATION") for r in triggered_rules)
            and cex_inflow >= 0.5
        ):
            return (
                "Abnormal outflow detected from a long-dormant whale wallet "
                "moving funds directly to a centralized exchange."
            )
        if risk_level in {"HIGH", "CRITICAL"}:
            return (
                f"High-risk wallet activity detected (anomaly score {anomaly_score:.2f}) "
                f"aligned with {predicted_signal} behavior."
            )
        if dormant > 180:
            return "Previously dormant wallet has resumed on-chain activity."
        if triggered_rules or anomaly_score >= 0.55:
            return (
                f"Moderate behavioral deviation detected (anomaly score {anomaly_score:.2f}); "
                "continued monitoring is recommended."
            )
        return "Wallet activity aligns with historical baseline behavior."
