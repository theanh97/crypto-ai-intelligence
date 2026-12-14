"""Unit tests for time-windowed wallet feature engineering."""

from datetime import UTC, datetime, timedelta

from data_pipeline.collectors.onchain_collector import OnchainTransaction
from data_pipeline.features.wallet_features import compute_wallet_features


def test_empty_wallet_history_returns_safe_defaults() -> None:
    features = compute_wallet_features([], "0xabc")
    assert features["tx_count_24h"] == 0.0
    assert features["tx_value_zscore_30d"] == 0.0
    assert features["dormant_days"] == 365.0


def test_dormant_whale_cex_inflow_features() -> None:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
    wallet = "0x71c7656ec7ab88b098defb751b7401b5f6d8976f"
    txs = [
        OnchainTransaction(
            tx_hash="0x1",
            chain="ethereum",
            block_number=20_000_000,
            block_timestamp=now - timedelta(days=200),
            from_address=wallet,
            to_address="0xother",
            value_usd=1_000.0,
            gas_price_gwei=20.0,
            is_contract_creation=False,
            internal_tx_count=1,
            dex_slippage_bps=10.0,
            is_cex_inflow=False,
            is_cex_outflow=False,
        ),
        OnchainTransaction(
            tx_hash="0x2",
            chain="ethereum",
            block_number=21_000_000,
            block_timestamp=now - timedelta(minutes=15),
            from_address=wallet,
            to_address="0x28c6c06298d514db089934071355e5743bf21d60",
            value_usd=600_000.0,
            gas_price_gwei=50.0,
            is_contract_creation=False,
            internal_tx_count=2,
            dex_slippage_bps=15.0,
            is_cex_inflow=True,
            is_cex_outflow=False,
        ),
    ]

    features = compute_wallet_features(txs, wallet, reference_time=now, network_avg_gas_gwei=25.0)
    assert features["tx_count_1h"] == 1.0
    assert features["tx_count_24h"] == 1.0
    assert features["tx_value_usd"] == 600_000.0
    assert features["cex_inflow_ratio_24h"] == 1.0
    assert features["dormant_days"] > 199.0
    assert features["gas_price_ratio_network_avg"] == 2.0
