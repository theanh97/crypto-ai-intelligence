"""Redis feature store cache with graceful in-memory fallback."""

import json
import logging
from typing import Any

import redis

logger = logging.getLogger(__name__)


class FeatureCache:
    """Caches computed wallet and market feature vectors in Redis."""

    def __init__(self, redis_url: str, ttl_seconds: int = 300) -> None:
        self._ttl_seconds = ttl_seconds
        self._memory_fallback: dict[str, dict[str, float]] = {}
        self._client: redis.Redis | None = None
        try:
            self._client = redis.Redis.from_url(
                redis_url, decode_responses=True, socket_connect_timeout=1.0
            )
        except Exception as exc:
            logger.warning("Redis client initialization failed, using memory fallback: %s", exc)
            self._client = None

    @staticmethod
    def wallet_key(chain: str, wallet_address: str) -> str:
        """Build canonical Redis key for wallet features."""
        return f"wallet:{chain.lower()}:{wallet_address.lower()}:features"

    @staticmethod
    def market_key(symbol: str) -> str:
        """Build canonical Redis key for market features."""
        return f"market:{symbol.upper()}:features"

    def set_features(self, key: str, features: dict[str, Any]) -> None:
        """Write feature vector to Redis (or fallback store)."""
        self._memory_fallback[key] = {k: float(v) for k, v in features.items()}
        if self._client is None:
            return
        try:
            self._client.setex(key, self._ttl_seconds, json.dumps(features))
        except redis.RedisError as exc:
            logger.warning("Redis setex failed for key %s: %s", key, exc)

    def get_features(self, key: str) -> dict[str, float] | None:
        """Read feature vector from Redis (or fallback store)."""
        if self._client is not None:
            try:
                raw = self._client.get(key)
                if raw is not None:
                    data = json.loads(raw)
                    return {k: float(v) for k, v in data.items()}
            except redis.RedisError as exc:
                logger.warning("Redis get failed for key %s: %s", key, exc)
        return self._memory_fallback.get(key)

    def ping(self) -> bool:
        """Check whether Redis is reachable."""
        if self._client is None:
            return False
        try:
            return bool(self._client.ping())
        except redis.RedisError:
            return False
