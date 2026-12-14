"""Periodic scheduler for collecting raw data and updating the feature store."""

import logging
import time
from datetime import UTC, datetime

from data_pipeline.collectors.market_collector import MarketCollector
from data_pipeline.collectors.onchain_collector import OnchainCollector
from data_pipeline.config import DataPipelineSettings, get_pipeline_settings
from data_pipeline.db.redis_cache import FeatureCache
from data_pipeline.features.market_features import compute_market_features
from data_pipeline.features.wallet_features import compute_wallet_features

logger = logging.getLogger(__name__)


class PipelineScheduler:
    """Orchestrates periodic collection and feature caching."""

    def __init__(self, settings: DataPipelineSettings | None = None) -> None:
        self._settings = settings or get_pipeline_settings()
        self._onchain = OnchainCollector(
            rpc_url=self._settings.web3_rpc_url,
            use_mock=self._settings.use_mock_providers,
        )
        self._market = MarketCollector(
            exchange_id=self._settings.cex_exchange_id,
            use_mock=self._settings.use_mock_providers,
        )
        self._cache = FeatureCache(
            redis_url=self._settings.redis_url,
            ttl_seconds=self._settings.feature_cache_ttl_seconds,
        )

    def run_once(
        self,
        wallets: list[tuple[str, str]],
        symbols: list[str],
    ) -> dict[str, int]:
        """Execute one full ingestion and feature computation cycle."""
        now = datetime.now(UTC)
        wallet_count = 0
        market_count = 0

        for chain, address in wallets:
            txs = self._onchain.fetch_wallet_transactions(address, chain=chain)
            features = compute_wallet_features(txs, address, reference_time=now)
            self._cache.set_features(FeatureCache.wallet_key(chain, address), features)
            wallet_count += 1

        for symbol in symbols:
            snapshots = self._market.fetch_market_history(symbol=symbol)
            features = compute_market_features(snapshots)
            self._cache.set_features(FeatureCache.market_key(symbol), features)
            market_count += 1

        logger.info(
            "Pipeline cycle complete: %d wallets, %d markets updated.",
            wallet_count,
            market_count,
        )
        return {"wallets_updated": wallet_count, "markets_updated": market_count}

    def run_forever(
        self,
        wallets: list[tuple[str, str]],
        symbols: list[str],
        interval_seconds: int = 60,
    ) -> None:
        """Continuously run the pipeline at the configured interval."""
        while True:
            try:
                self.run_once(wallets=wallets, symbols=symbols)
            except Exception as exc:
                logger.exception("Pipeline cycle failed: %s", exc)
            time.sleep(interval_seconds)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    scheduler = PipelineScheduler()
    scheduler.run_once(
        wallets=[("ethereum", "0x71C7656EC7ab88b098defB751B7401B5f6d8976F")],
        symbols=["ETH/USDT", "BTC/USDT"],
    )
