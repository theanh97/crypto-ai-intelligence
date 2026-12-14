"""Database repository for storing raw data, features, and inference logs."""

import logging
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from data_pipeline.db.models import (
    Base,
    InferenceLogORM,
    MarketFeatureORM,
    MarketTickORM,
    RawTransactionORM,
    WalletFeatureORM,
)

logger = logging.getLogger(__name__)


class IntelligenceRepository:
    """Synchronous SQLAlchemy repository for TimescaleDB/PostgreSQL."""

    def __init__(self, dsn: str) -> None:
        self._engine = create_engine(dsn, pool_pre_ping=True, future=True)
        self._session_factory = sessionmaker(
            bind=self._engine, expire_on_commit=False, class_=Session
        )

    def create_tables(self) -> None:
        """Create tables when running against a fresh SQLite/Postgres database."""
        Base.metadata.create_all(self._engine)

    def save_transactions(self, records: list[dict[str, Any]]) -> int:
        """Persist a batch of normalized on-chain transactions."""
        if not records:
            return 0
        with self._session_factory() as session:
            for item in records:
                session.merge(RawTransactionORM(**item))
            session.commit()
        return len(records)

    def save_market_ticks(self, ticks: list[dict[str, Any]]) -> int:
        """Persist a batch of market tick snapshots."""
        if not ticks:
            return 0
        with self._session_factory() as session:
            for tick in ticks:
                session.merge(MarketTickORM(**tick))
            session.commit()
        return len(ticks)

    def save_wallet_features(
        self, wallet_address: str, chain: str, features: dict[str, float], computed_at: datetime
    ) -> None:
        """Store computed wallet features."""
        with self._session_factory() as session:
            session.merge(
                WalletFeatureORM(
                    wallet_address=wallet_address.lower(),
                    chain=chain.lower(),
                    computed_at=computed_at,
                    features=features,
                )
            )
            session.commit()

    def save_market_features(
        self, symbol: str, features: dict[str, float], computed_at: datetime
    ) -> None:
        """Store computed market features."""
        with self._session_factory() as session:
            session.merge(
                MarketFeatureORM(
                    symbol=symbol.upper(),
                    computed_at=computed_at,
                    features=features,
                )
            )
            session.commit()

    def log_inference(
        self,
        request_type: str,
        entity_id: str,
        chain: str | None,
        anomaly_score: float,
        risk_level: str,
        predicted_signal: str | None,
        signal_confidence: float | None,
        triggered_rules: list[str],
        latency_ms: float,
    ) -> None:
        """Record an inference event for monitoring and auditing."""
        with self._session_factory() as session:
            session.add(
                InferenceLogORM(
                    request_type=request_type,
                    entity_id=entity_id,
                    chain=chain,
                    created_at=datetime.now(UTC),
                    anomaly_score=anomaly_score,
                    risk_level=risk_level,
                    predicted_signal=predicted_signal,
                    signal_confidence=signal_confidence,
                    triggered_rules=triggered_rules,
                    latency_ms=latency_ms,
                )
            )
            session.commit()
