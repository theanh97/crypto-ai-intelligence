"""Model evaluation and ONNX parity verification."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from ml_core.models.anomaly_isolation_forest import (
    AnomalyIsolationForest,
    normalize_anomaly_score,
)
from ml_core.models.predictive_classifier import PredictiveSignalClassifier
from ml_core.schemas import SIGNAL_LABELS
from ml_core.train import generate_synthetic_wallet_dataset

logger = logging.getLogger(__name__)


def evaluate_models(artifacts_dir: Path) -> dict:
    """Evaluate trained models and verify ONNX Runtime parity."""
    x, y_anomaly, y_signal = generate_synthetic_wallet_dataset(n_samples=3000, seed=42)
    split = int(len(x) * 0.8)
    x_train, x_test = x[:split], x[split:]
    y_anom_test = y_anomaly[split:]
    y_sig_train, y_sig_test = y_signal[:split], y_signal[split:]

    # 1. Re-fit reference sklearn models to verify parity against exported ONNX
    ref_anom = AnomalyIsolationForest(contamination=0.12, n_estimators=150, random_state=42)
    ref_anom.fit(x_train)
    sk_raw = ref_anom.raw_scores(x_test)

    anom_sess = ort.InferenceSession(
        str(artifacts_dir / "isolation_forest_v1.0.onnx"),
        providers=["CPUExecutionProvider"],
    )
    input_name = anom_sess.get_inputs()[0].name
    ort_outputs = anom_sess.run(None, {input_name: x_test.astype(np.float32)})
    ort_raw = np.asarray(ort_outputs[1]).reshape(-1)
    anom_max_diff = float(np.max(np.abs(sk_raw - ort_raw)))

    anom_probs = normalize_anomaly_score(ort_raw)
    anom_preds = (anom_probs >= 0.5).astype(np.int64)

    # 2. Classifier evaluation & parity
    ref_clf = PredictiveSignalClassifier(n_estimators=150, max_depth=10, random_state=42)
    ref_clf.fit(x_train, y_sig_train)
    sk_probs = ref_clf.predict_proba(x_test)

    clf_sess = ort.InferenceSession(
        str(artifacts_dir / "predictive_classifier_v1.0.onnx"),
        providers=["CPUExecutionProvider"],
    )
    clf_input = clf_sess.get_inputs()[0].name
    ort_clf_outputs = clf_sess.run(None, {clf_input: x_test.astype(np.float32)})
    ort_probs = np.asarray(ort_clf_outputs[1], dtype=np.float32)
    clf_max_diff = float(np.max(np.abs(sk_probs - ort_probs)))
    clf_preds = np.argmax(ort_probs, axis=1)

    metrics = {
        "anomaly_detection": {
            "precision": round(float(precision_score(y_anom_test, anom_preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_anom_test, anom_preds, zero_division=0)), 4),
            "f1": round(float(f1_score(y_anom_test, anom_preds, zero_division=0)), 4),
            "pr_auc": round(float(average_precision_score(y_anom_test, anom_probs)), 4),
            "onnx_max_abs_diff": anom_max_diff,
        },
        "predictive_classifier": {
            "macro_f1": round(float(f1_score(y_sig_test, clf_preds, average="macro")), 4),
            "onnx_max_abs_diff": clf_max_diff,
            "report": classification_report(
                y_sig_test, clf_preds, target_names=list(SIGNAL_LABELS), output_dict=True
            ),
        },
    }
    logger.info("Evaluation metrics: %s", json.dumps(metrics, indent=2))
    return metrics


def main() -> None:
    """CLI entry point for model evaluation."""
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Evaluate ONNX models and parity.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    evaluate_models(args.artifacts_dir)


if __name__ == "__main__":
    main()
