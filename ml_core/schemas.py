"""Canonical feature ordering and label schemas shared between training and inference."""

from collections.abc import Mapping, Sequence

import numpy as np

WALLET_FEATURE_ORDER: tuple[str, ...] = (
    "tx_count_1h",
    "tx_count_24h",
    "tx_count_7d",
    "tx_value_usd",
    "tx_value_mean_30d",
    "tx_value_max_30d",
    "tx_value_zscore_30d",
    "new_contract_interaction_ratio",
    "holding_period_avg_days",
    "cex_inflow_ratio_24h",
    "cex_outflow_ratio_24h",
    "dormant_days",
    "gas_price_ratio_network_avg",
    "internal_tx_complexity",
    "dex_slippage_bps",
)

MARKET_FEATURE_ORDER: tuple[str, ...] = (
    "cex_dex_spread_pct",
    "volume_spike_zscore",
    "liquidity_depth_change_pct",
    "volatility_1h",
    "volatility_24h",
)

SIGNAL_LABELS: tuple[str, ...] = (
    "NORMAL",
    "ACCUMULATION",
    "POTENTIAL_SELL_PRESSURE",
    "LIQUIDITY_RISK",
)


def vectorize_features(
    features: Mapping[str, float], feature_order: Sequence[str] = WALLET_FEATURE_ORDER
) -> np.ndarray:
    """Convert a feature dictionary into a (1, N) float32 numpy array in canonical order."""
    row = [float(features.get(name, 0.0)) for name in feature_order]
    return np.asarray([row], dtype=np.float32)
