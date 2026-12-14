"""Market microstructure and liquidity feature engineering."""

import math
from collections.abc import Sequence

from data_pipeline.collectors.market_collector import MarketSnapshot


def compute_market_features(snapshots: Sequence[MarketSnapshot]) -> dict[str, float]:
    """Compute CEX-DEX spread, volume z-score, liquidity change, and volatility features."""
    if not snapshots:
        return {
            "cex_dex_spread_pct": 0.0,
            "volume_spike_zscore": 0.0,
            "liquidity_depth_change_pct": 0.0,
            "volatility_1h": 0.0,
            "volatility_24h": 0.0,
            "latest_cex_price": 0.0,
            "latest_volume_usd": 0.0,
        }

    ordered = sorted(snapshots, key=lambda s: s.timestamp)
    latest = ordered[-1]

    cex_dex_spread_pct = (
        abs(latest.dex_price - latest.cex_price) / latest.cex_price * 100.0
        if latest.cex_price > 0
        else 0.0
    )

    volumes = [s.volume_usd for s in ordered]
    vol_mean = sum(volumes) / len(volumes)
    vol_var = sum((v - vol_mean) ** 2 for v in volumes) / len(volumes)
    vol_std = math.sqrt(vol_var)
    volume_spike_zscore = (latest.volume_usd - vol_mean) / vol_std if vol_std > 1e-9 else 0.0

    # Liquidity depth change vs 24h baseline (or earliest available)
    baseline_idx = max(0, len(ordered) - 24)
    baseline_liq = ordered[baseline_idx].liquidity_depth_usd
    liquidity_change_pct = (
        ((latest.liquidity_depth_usd - baseline_liq) / baseline_liq) * 100.0
        if baseline_liq > 0
        else 0.0
    )

    # Log-return volatility over 1h (latest step) and 24h window
    returns: list[float] = []
    for prev, curr in zip(ordered[:-1], ordered[1:], strict=False):
        if prev.cex_price > 0 and curr.cex_price > 0:
            returns.append(math.log(curr.cex_price / prev.cex_price))

    volatility_1h = abs(returns[-1]) * 100.0 if returns else 0.0
    recent_24 = returns[-24:]
    if len(recent_24) >= 2:
        r_mean = sum(recent_24) / len(recent_24)
        r_var = sum((r - r_mean) ** 2 for r in recent_24) / len(recent_24)
        volatility_24h = math.sqrt(r_var) * 100.0
    else:
        volatility_24h = volatility_1h

    return {
        "cex_dex_spread_pct": round(float(cex_dex_spread_pct), 4),
        "volume_spike_zscore": round(float(volume_spike_zscore), 4),
        "liquidity_depth_change_pct": round(float(liquidity_change_pct), 4),
        "volatility_1h": round(float(volatility_1h), 4),
        "volatility_24h": round(float(volatility_24h), 4),
        "latest_cex_price": round(float(latest.cex_price), 4),
        "latest_volume_usd": round(float(latest.volume_usd), 2),
    }
