"""ONNX Runtime parity and evaluation tests."""

from pathlib import Path

import numpy as np

from ml_core.evaluate import evaluate_models
from ml_core.monitoring import compute_psi


def test_onnx_parity_within_tolerance(trained_artifacts_dir: Path) -> None:
    metrics = evaluate_models(trained_artifacts_dir)
    assert metrics["anomaly_detection"]["onnx_max_abs_diff"] < 1e-4
    assert metrics["predictive_classifier"]["onnx_max_abs_diff"] < 0.01
    assert metrics["predictive_classifier"]["macro_f1"] > 0.80


def test_psi_drift_detection() -> None:
    rng = np.random.default_rng(0)
    baseline = rng.normal(0.0, 1.0, 1000)
    no_drift = rng.normal(0.0, 1.0, 1000)
    drifted = rng.normal(3.0, 1.5, 1000)

    assert compute_psi(baseline, no_drift) < 0.1
    assert compute_psi(baseline, drifted) > 0.25
