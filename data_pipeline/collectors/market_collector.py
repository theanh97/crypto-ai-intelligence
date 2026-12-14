"""CEX and DEX market data collector using CCXT and deterministic mock mode."""

import hashlib
import logging
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import ccxt

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MarketSnapshot:
    """Normalized CEX/DEX market tick snapshot."""

    symbol: str
    exchange: str
    timestamp: datetime
    cex_price: float
    dex_price: float
    volume_usd: float
    liquidity_depth_usd: float


class MarketCollector:
    """Collects CEX and DEX price, volume, and liquidity snapshots."""

    def __init__(self, exchange_id: str = "binance", use_mock: bool = True) -> None:
        self._exchange_id = exchange_id
        self._use_mock = use_mock
        self._exchange = None
        if not self._use_mock:
            exchange_cls = getattr(ccxt, exchange_id, None)
            if exchange_cls is not None:
                self._exchange = exchange_cls({"enableRateLimit": True})

    def fetch_market_history(
        self, symbol: str = "ETH/USDT", limit: int = 48
    ) -> list[MarketSnapshot]:
        """Fetch hourly CEX/DEX snapshots for a trading pair."""
        if self._use_mock or self._exchange is None:
            return self._generate_mock_snapshots(symbol, limit)

        try:
            ohlcv = self._exchange.fetch_ohlcv(symbol, timeframe="1h", limit=limit)
            snapshots: list[MarketSnapshot] = []
            for candle in ohlcv:
                ts_ms, _, _, _, close_price, base_vol = candle
                cex_price = float(close_price)
                snapshots.append(
                    MarketSnapshot(
                        symbol=symbol.upper(),
                        exchange=self._exchange_id,
                        timestamp=datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC),
                        cex_price=cex_price,
                        dex_price=cex_price * 1.0005,
                        volume_usd=float(base_vol) * cex_price,
                        liquidity_depth_usd=25_000_000.0,
                    )
                )
            return snapshots
        except Exception as exc:
            logger.warning("CCXT fetch failed for %s (%s); using mock snapshots.", symbol, exc)
            return self._generate_mock_snapshots(symbol, limit)

    def _generate_mock_snapshots(self, symbol: str, limit: int) -> list[MarketSnapshot]:
        """Generate deterministic hourly market snapshots."""
        now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
        seed = int(hashlib.sha256(symbol.encode("utf-8")).hexdigest()[:6], 16)
        base_price = (
            3200.0 if "ETH" in symbol.upper() else 65000.0 if "BTC" in symbol.upper() else 150.0
        )
        snapshots: list[MarketSnapshot] = []

        for idx in range(limit):
            hours_ago = limit - 1 - idx
            wave = math.sin((idx + (seed % 10)) * 0.35)
            cex_price = base_price * (1.0 + 0.012 * wave)
            dex_price = cex_price * (1.0 + 0.0012 * math.cos(idx * 0.5))
            volume_usd = 12_000_000.0 * (1.0 + 0.25 * abs(wave))
            liquidity_usd = 30_000_000.0 * (1.0 + 0.05 * wave)
            snapshots.append(
                MarketSnapshot(
                    symbol=symbol.upper(),
                    exchange=self._exchange_id,
                    timestamp=now - timedelta(hours=hours_ago),
                    cex_price=round(cex_price, 4),
                    dex_price=round(dex_price, 4),
                    volume_usd=round(volume_usd, 2),
                    liquidity_depth_usd=round(liquidity_usd, 2),
                )
            )
        return snapshots
