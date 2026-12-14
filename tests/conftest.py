"""Shared pytest fixtures for unit and integration tests."""

from pathlib import Path

import pytest

from ml_core.train import run_training


@pytest.fixture(scope="session")
def trained_artifacts_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Train baseline ONNX models into a temporary directory once per test session."""
    artifacts_dir = tmp_path_factory.mktemp("artifacts")
    run_training(artifacts_dir)
    return artifacts_dir
