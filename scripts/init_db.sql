-- Initialize TimescaleDB extension and core intelligence tables

CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS raw_transactions (
    tx_hash TEXT NOT NULL,
    chain TEXT NOT NULL,
    block_number BIGINT NOT NULL,
    block_timestamp TIMESTAMPTZ NOT NULL,
    from_address TEXT NOT NULL,
    to_address TEXT,
    value_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    gas_price_gwei DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    is_contract_creation BOOLEAN NOT NULL DEFAULT FALSE,
    internal_tx_count INTEGER NOT NULL DEFAULT 0,
    dex_slippage_bps DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    is_cex_inflow BOOLEAN NOT NULL DEFAULT FALSE,
    is_cex_outflow BOOLEAN NOT NULL DEFAULT FALSE,
    PRIMARY KEY (tx_hash, block_timestamp)
);

SELECT create_hypertable('raw_transactions', 'block_timestamp', if_not_exists => TRUE);
CREATE INDEX IF NOT EXISTS idx_raw_tx_from ON raw_transactions (from_address, block_timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_raw_tx_to ON raw_transactions (to_address, block_timestamp DESC);

CREATE TABLE IF NOT EXISTS market_ticks (
    symbol TEXT NOT NULL,
    exchange TEXT NOT NULL,
    timestamp TIMESTAMPTZ NOT NULL,
    cex_price DOUBLE PRECISION NOT NULL,
    dex_price DOUBLE PRECISION NOT NULL,
    volume_usd DOUBLE PRECISION NOT NULL,
    liquidity_depth_usd DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (symbol, exchange, timestamp)
);

SELECT create_hypertable('market_ticks', 'timestamp', if_not_exists => TRUE);

CREATE TABLE IF NOT EXISTS wallet_features (
    wallet_address TEXT NOT NULL,
    chain TEXT NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL,
    features JSONB NOT NULL,
    PRIMARY KEY (wallet_address, chain, computed_at)
);

SELECT create_hypertable('wallet_features', 'computed_at', if_not_exists => TRUE);

CREATE TABLE IF NOT EXISTS market_features (
    symbol TEXT NOT NULL,
    computed_at TIMESTAMPTZ NOT NULL,
    features JSONB NOT NULL,
    PRIMARY KEY (symbol, computed_at)
);

SELECT create_hypertable('market_features', 'computed_at', if_not_exists => TRUE);

CREATE TABLE IF NOT EXISTS inference_logs (
    id BIGSERIAL,
    request_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    chain TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    anomaly_score DOUBLE PRECISION NOT NULL,
    risk_level TEXT NOT NULL,
    predicted_signal TEXT,
    signal_confidence DOUBLE PRECISION,
    triggered_rules JSONB NOT NULL DEFAULT '[]'::jsonb,
    latency_ms DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (id, created_at)
);

SELECT create_hypertable('inference_logs', 'created_at', if_not_exists => TRUE);
