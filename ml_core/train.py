"""Offline training pipeline for anomaly detection and predictive classification."""

import argparse
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from ml_core.models.anomaly_isolation_forest import AnomalyIsolationForest
from ml_core.models.predictive_classifier import PredictiveSignalClassifier
from ml_core.schemas import SIGNAL_LABELS, WALLET_FEATURE_ORDER

logger = logging.getLogger(__name__)


def generate_synthetic_wallet_dataset(
    n_samples: int = 3000, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate a reproducible synthetic wallet feature dataset.

    Returns:
        X: float32 array of shape (n_samples, len(WALLET_FEATURE_ORDER))
        y_anomaly: binary anomaly labels (1 = anomaly, 0 = normal)
        y_signal: multiclass labels indexed into SIGNAL_LABELS
    """
    rng = np.random.default_rng(seed)
    n_features = len(WALLET_FEATURE_ORDER)
    x = np.zeros((n_samples, n_features), dtype=np.float32)
    y_anomaly = np.zeros(n_samples, dtype=np.int64)
    y_signal = np.zeros(n_samples, dtype=np.int64)

    n_normal = int(n_samples * 0.75)
    n_accum = int(n_samples * 0.10)
    n_sell = int(n_samples * 0.10)
    n_liq = n_samples - n_normal - n_accum - n_sell

    # 0: NORMAL baseline traffic
    x[:n_normal, 0] = rng.poisson(0.5, n_normal)  # tx_count_1h
    x[:n_normal, 1] = rng.poisson(4.0, n_normal)  # tx_count_24h
    x[:n_normal, 2] = rng.poisson(20.0, n_normal)  # tx_count_7d
    x[:n_normal, 3] = rng.lognormal(7.5, 0.8, n_normal)  # tx_value_usd (~$1.8k)
    x[:n_normal, 4] = x[:n_normal, 3] * rng.uniform(0.8, 1.2, n_normal)  # tx_value_mean_30d
    x[:n_normal, 5] = x[:n_normal, 4] * rng.uniform(1.5, 3.0, n_normal)  # tx_value_max_30d
    x[:n_normal, 6] = rng.normal(0.0, 0.8, n_normal)  # tx_value_zscore_30d
    x[:n_normal, 7] = rng.uniform(0.0, 0.25, n_normal)  # new_contract_interaction_ratio
    x[:n_normal, 8] = rng.uniform(5.0, 45.0, n_normal)  # holding_period_avg_days
    x[:n_normal, 9] = rng.uniform(0.0, 0.30, n_normal)  # cex_inflow_ratio_24h
    x[:n_normal, 10] = rng.uniform(0.0, 0.30, n_normal)  # cex_outflow_ratio_24h
    x[:n_normal, 11] = rng.uniform(0.1, 14.0, n_normal)  # dormant_days
    x[:n_normal, 12] = rng.normal(1.0, 0.15, n_normal).clip(0.5, 2.0)  # gas_price_ratio
    x[:n_normal, 13] = rng.integers(1, 5, n_normal)  # internal_tx_complexity
    x[:n_normal, 14] = rng.uniform(5.0, 40.0, n_normal)  # dex_slippage_bps

    # 1: ACCUMULATION (high CEX outflow, longer holding)
    s1, e1 = n_normal, n_normal + n_accum
    x[s1:e1] = x[:n_accum].copy()
    x[s1:e1, 3] = rng.uniform(40_000, 250_000, n_accum)
    x[s1:e1, 6] = rng.uniform(1.5, 4.0, n_accum)
    x[s1:e1, 9] = rng.uniform(0.0, 0.10, n_accum)
    x[s1:e1, 10] = rng.uniform(0.65, 0.98, n_accum)
    y_signal[s1:e1] = SIGNAL_LABELS.index("ACCUMULATION")

    # 2: POTENTIAL_SELL_PRESSURE (dormant whale -> CEX inflow)
    s2, e2 = e1, e1 + n_sell
    x[s2:e2] = x[:n_sell].copy()
    x[s2:e2, 3] = rng.uniform(150_000, 1_500_000, n_sell)
    x[s2:e2, 6] = rng.uniform(3.5, 8.5, n_sell)
    x[s2:e2, 9] = rng.uniform(0.75, 1.0, n_sell)
    x[s2:e2, 10] = rng.uniform(0.0, 0.05, n_sell)
    x[s2:e2, 11] = rng.uniform(120.0, 500.0, n_sell)
    x[s2:e2, 12] = rng.uniform(1.8, 4.5, n_sell)
    y_anomaly[s2:e2] = 1
    y_signal[s2:e2] = SIGNAL_LABELS.index("POTENTIAL_SELL_PRESSURE")

    # 3: LIQUIDITY_RISK (high slippage, wash-trading frequency, new contracts)
    s3 = e2
    x[s3:] = x[:n_liq].copy()
    x[s3:, 1] = rng.integers(80, 220, n_liq)
    x[s3:, 3] = rng.uniform(25_000, 300_000, n_liq)
    x[s3:, 6] = rng.uniform(2.5, 6.0, n_liq)
    x[s3:, 7] = rng.uniform(0.6, 1.0, n_liq)
    x[s3:, 8] = rng.uniform(0.01, 0.1, n_liq)
    x[s3:, 13] = rng.integers(8, 25, n_liq)
    x[s3:, 14] = rng.uniform(250.0, 900.0, n_liq)
    y_anomaly[s3:] = 1
    y_signal[s3:] = SIGNAL_LABELS.index("LIQUIDITY_RISK")

    perm = rng.permutation(n_samples)
    return x[perm], y_anomaly[perm], y_signal[perm]


def run_training(artifacts_dir: Path) -> dict:
    """Train anomaly and predictive models, export ONNX, and save metadata.json."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    x, y_anomaly, y_signal = generate_synthetic_wallet_dataset(n_samples=3000, seed=42)

    split = int(len(x) * 0.8)
    x_train, y_sig_train = x[:split], y_signal[:split]

    # Train Isolation Forest on normal-dominant training data
    anomaly_model = AnomalyIsolationForest(contamination=0.12, n_estimators=150, random_state=42)
    anomaly_model.fit(x_train)
    anomaly_onnx_name = "isolation_forest_v1.0.onnx"
    anomaly_model.export_onnx(artifacts_dir / anomaly_onnx_name)

    # Train Predictive Classifier
    classifier_model = PredictiveSignalClassifier(n_estimators=150, max_depth=10, random_state=42)
    classifier_model.fit(x_train, y_sig_train)
    classifier_onnx_name = "predictive_classifier_v1.0.onnx"
    classifier_model.export_onnx(artifacts_dir / classifier_onnx_name)

    # Compute baseline feature statistics for XAI Z-score & drift checks
    feature_stats: dict[str, dict[str, float]] = {}
    for idx, feat_name in enumerate(WALLET_FEATURE_ORDER):
        col = x_train[:, idx].astype(np.float64)
        feature_stats[feat_name] = {
            "mean": round(float(np.mean(col)), 6),
            "std": round(float(max(np.std(col), 1e-6)), 6),
            "median": round(float(np.median(col)), 6),
        }

    metadata = {
        "trained_at": datetime.now(UTC).isoformat(),
        "anomaly_model": anomaly_onnx_name,
        "classifier_model": classifier_onnx_name,
        "wallet_feature_order": list(WALLET_FEATURE_ORDER),
        "signal_labels": list(SIGNAL_LABELS),
        "training_samples": int(len(x_train)),
        "anomaly_rate_train": round(float(np.mean(y_anomaly[:split])), 4),
        "feature_stats": feature_stats,
    }

    metadata_path = artifacts_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Saved ONNX models and metadata to %s", artifacts_dir)
    return metadata


def main() -> None:
    """CLI entry point for offline model training."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Train Crypto AI Intelligence models.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    run_training(args.artifacts_dir)


if __name__ == "__main__":
    main()
