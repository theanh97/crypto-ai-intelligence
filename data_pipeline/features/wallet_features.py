"""Time-windowed wallet behavior feature engineering."""

import math
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from data_pipeline.collectors.onchain_collector import OnchainTransaction


def compute_wallet_features(
    transactions: Sequence[OnchainTransaction],
    wallet_address: str,
    reference_time: datetime | None = None,
    network_avg_gas_gwei: float = 25.0,
) -> dict[str, float]:
    """Compute time-windowed behavioral features for an EVM wallet.

    Windows covered: 1h, 24h, 7d, and 30d baseline.
    Handles empty history, dormant wallets, and zero-variance baselines safely.
    """
    ref_time = reference_time or datetime.now(UTC)
    normalized = wallet_address.lower()
    relevant = [
        tx
        for tx in transactions
        if tx.from_address.lower() == normalized or (tx.to_address or "").lower() == normalized
    ]

    if not relevant:
        return {
            "tx_count_1h": 0.0,
            "tx_count_24h": 0.0,
            "tx_count_7d": 0.0,
            "tx_value_usd": 0.0,
            "tx_value_mean_30d": 0.0,
            "tx_value_max_30d": 0.0,
            "tx_value_zscore_30d": 0.0,
            "new_contract_interaction_ratio": 0.0,
            "holding_period_avg_days": 0.0,
            "cex_inflow_ratio_24h": 0.0,
            "cex_outflow_ratio_24h": 0.0,
            "dormant_days": 365.0,
            "gas_price_ratio_network_avg": 1.0,
            "internal_tx_complexity": 0.0,
            "dex_slippage_bps": 0.0,
        }

    relevant_sorted = sorted(relevant, key=lambda t: t.block_timestamp)
    latest_tx = relevant_sorted[-1]

    t_1h = ref_time - timedelta(hours=1)
    t_24h = ref_time - timedelta(hours=24)
    t_7d = ref_time - timedelta(days=7)
    t_30d = ref_time - timedelta(days=30)

    txs_1h = [tx for tx in relevant_sorted if tx.block_timestamp >= t_1h]
    txs_24h = [tx for tx in relevant_sorted if tx.block_timestamp >= t_24h]
    txs_7d = [tx for tx in relevant_sorted if tx.block_timestamp >= t_7d]
    txs_30d = [tx for tx in relevant_sorted if tx.block_timestamp >= t_30d]

    values_30d = [tx.value_usd for tx in txs_30d] or [latest_tx.value_usd]
    mean_30d = sum(values_30d) / len(values_30d)
    max_30d = max(values_30d)
    variance = sum((v - mean_30d) ** 2 for v in values_30d) / len(values_30d)
    std_30d = math.sqrt(variance)

    latest_value = latest_tx.value_usd
    zscore_30d = (latest_value - mean_30d) / std_30d if std_30d > 1e-9 else 0.0

    # Dormant days before the latest transaction (or since last tx if older)
    if len(relevant_sorted) >= 2:
        prev_tx = relevant_sorted[-2]
        dormant_days = max(
            0.0, (latest_tx.block_timestamp - prev_tx.block_timestamp).total_seconds() / 86400.0
        )
    else:
        dormant_days = max(0.0, (ref_time - latest_tx.block_timestamp).total_seconds() / 86400.0)

    # CEX inflow / outflow ratios over 24h (fallback to latest tx if 24h window is empty)
    window_for_cex = txs_24h if txs_24h else [latest_tx]
    total_vol_24h = sum(tx.value_usd for tx in window_for_cex)
    if total_vol_24h > 0:
        cex_inflow_ratio = (
            sum(tx.value_usd for tx in window_for_cex if tx.is_cex_inflow) / total_vol_24h
        )
        cex_outflow_ratio = (
            sum(tx.value_usd for tx in window_for_cex if tx.is_cex_outflow) / total_vol_24h
        )
    else:
        cex_inflow_ratio = 0.0
        cex_outflow_ratio = 0.0

    # New contract interaction ratio across 7d (or all)
    window_7d = txs_7d if txs_7d else relevant_sorted
    contract_interactions = sum(1 for tx in window_7d if tx.is_contract_creation)
    new_contract_ratio = contract_interactions / len(window_7d)

    # Average holding period proxy: mean inter-transaction interval in days
    if len(relevant_sorted) >= 2:
        span_days = (
            relevant_sorted[-1].block_timestamp - relevant_sorted[0].block_timestamp
        ).total_seconds() / 86400.0
        holding_period_avg_days = max(0.0, span_days / (len(relevant_sorted) - 1))
    else:
        holding_period_avg_days = dormant_days

    safe_net_gas = max(network_avg_gas_gwei, 1e-6)
    gas_ratio = latest_tx.gas_price_gwei / safe_net_gas

    return {
        "tx_count_1h": float(len(txs_1h)),
        "tx_count_24h": float(len(txs_24h)),
        "tx_count_7d": float(len(txs_7d)),
        "tx_value_usd": round(float(latest_value), 4),
        "tx_value_mean_30d": round(float(mean_30d), 4),
        "tx_value_max_30d": round(float(max_30d), 4),
        "tx_value_zscore_30d": round(float(zscore_30d), 4),
        "new_contract_interaction_ratio": round(float(new_contract_ratio), 4),
        "holding_period_avg_days": round(float(holding_period_avg_days), 4),
        "cex_inflow_ratio_24h": round(float(cex_inflow_ratio), 4),
        "cex_outflow_ratio_24h": round(float(cex_outflow_ratio), 4),
        "dormant_days": round(float(dormant_days), 4),
        "gas_price_ratio_network_avg": round(float(gas_ratio), 4),
        "internal_tx_complexity": round(float(latest_tx.internal_tx_count), 4),
        "dex_slippage_bps": round(float(latest_tx.dex_slippage_bps), 4),
    }
