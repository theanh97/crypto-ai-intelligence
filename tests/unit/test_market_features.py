"""Unit tests for market microstructure feature engineering."""

from datetime import UTC, datetime, timedelta

from data_pipeline.collectors.market_collector import MarketSnapshot
from data_pipeline.features.market_features import compute_market_features


def test_empty_market_snapshots() -> None:
    features = compute_market_features([])
    assert features["cex_dex_spread_pct"] == 0.0
    assert features["volume_spike_zscore"] == 0.0


def test_market_spread_and_volume_spike() -> None:
    now = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
    snapshots = [
        MarketSnapshot(
            symbol="ETH/USDT",
            exchange="binance",
            timestamp=now - timedelta(hours=2 - i),
            cex_price=3000.0,
            dex_price=3003.0 if i < 2 else 3060.0,
            volume_usd=1_000_000.0 if i < 2 else 5_000_000.0,
            liquidity_depth_usd=20_000_000.0 if i < 2 else 14_000_000.0,
        )
        for i in range(3)
    ]

    features = compute_market_features(snapshots)
    assert features["cex_dex_spread_pct"] == 2.0
    assert features["volume_spike_zscore"] > 1.0
    assert features["liquidity_depth_change_pct"] == -30.0
