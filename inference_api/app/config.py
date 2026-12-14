"""Configuration for the FastAPI inference service."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class InferenceSettings(BaseSettings):
    """Environment-backed settings for FastAPI and ONNX Runtime."""

    app_env: str = "development"
    log_level: str = "INFO"
    use_mock_providers: bool = True

    redis_url: str = "redis://localhost:6379/0"
    feature_cache_ttl_seconds: int = 300

    model_dir: Path = Path("artifacts")
    anomaly_model_filename: str = "isolation_forest_v1.0.onnx"
    classifier_model_filename: str = "predictive_classifier_v1.0.onnx"
    metadata_filename: str = "metadata.json"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache(maxsize=1)
def get_inference_settings() -> InferenceSettings:
    """Return cached inference settings."""
    return InferenceSettings()
