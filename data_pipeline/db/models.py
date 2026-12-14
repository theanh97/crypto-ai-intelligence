"""SQLAlchemy ORM models matching the TimescaleDB schema."""

from datetime import datetime

from sqlalchemy import BigInteger, Boolean, DateTime, Float, Integer, String
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.types import JSON


class Base(DeclarativeBase):
    """Base class for all ORM models."""


JSONType = JSON().with_variant(JSONB, "postgresql")


class RawTransactionORM(Base):
    """Normalized on-chain transaction record."""

    __tablename__ = "raw_transactions"

    tx_hash: Mapped[str] = mapped_column(String, primary_key=True)
    chain: Mapped[str] = mapped_column(String, nullable=False)
    block_number: Mapped[int] = mapped_column(BigInteger, nullable=False)
    block_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    from_address: Mapped[str] = mapped_column(String, nullable=False, index=True)
    to_address: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    value_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    gas_price_gwei: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    is_contract_creation: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    internal_tx_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dex_slippage_bps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    is_cex_inflow: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_cex_outflow: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)


class MarketTickORM(Base):
    """Time-series CEX/DEX market snapshot."""

    __tablename__ = "market_ticks"

    symbol: Mapped[str] = mapped_column(String, primary_key=True)
    exchange: Mapped[str] = mapped_column(String, primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    cex_price: Mapped[float] = mapped_column(Float, nullable=False)
    dex_price: Mapped[float] = mapped_column(Float, nullable=False)
    volume_usd: Mapped[float] = mapped_column(Float, nullable=False)
    liquidity_depth_usd: Mapped[float] = mapped_column(Float, nullable=False)


class WalletFeatureORM(Base):
    """Computed wallet feature vector snapshot."""

    __tablename__ = "wallet_features"

    wallet_address: Mapped[str] = mapped_column(String, primary_key=True)
    chain: Mapped[str] = mapped_column(String, primary_key=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    features: Mapped[dict] = mapped_column(JSONType, nullable=False)


class MarketFeatureORM(Base):
    """Computed market feature vector snapshot."""

    __tablename__ = "market_features"

    symbol: Mapped[str] = mapped_column(String, primary_key=True)
    computed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    features: Mapped[dict] = mapped_column(JSONType, nullable=False)


class InferenceLogORM(Base):
    """Audit log of intelligence API inferences."""

    __tablename__ = "inference_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_type: Mapped[str] = mapped_column(String, nullable=False)
    entity_id: Mapped[str] = mapped_column(String, nullable=False)
    chain: Mapped[str | None] = mapped_column(String, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String, nullable=False)
    predicted_signal: Mapped[str | None] = mapped_column(String, nullable=True)
    signal_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    triggered_rules: Mapped[list] = mapped_column(JSONType, nullable=False, default=list)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
