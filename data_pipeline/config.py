"""Configuration settings for the data pipeline."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class DataPipelineSettings(BaseSettings):
    """Environment-backed settings for collectors, storage, and caching."""

    app_env: str = "development"
    log_level: str = "INFO"
    use_mock_providers: bool = True

    postgres_dsn: str = (
        "postgresql+psycopg://crypto_ai:crypto_ai_secret@localhost:5432/crypto_intelligence"
    )
    redis_url: str = "redis://localhost:6379/0"
    feature_cache_ttl_seconds: int = 300

    web3_rpc_url: str = ""
    cex_exchange_id: str = "binance"
    dex_subgraph_url: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_pipeline_settings() -> DataPipelineSettings:
    """Return cached data pipeline settings."""
    return DataPipelineSettings()
