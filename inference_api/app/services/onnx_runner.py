"""ONNX Runtime model loader and low-latency inference runner."""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from ml_core.models.anomaly_isolation_forest import normalize_anomaly_score
from ml_core.schemas import SIGNAL_LABELS, WALLET_FEATURE_ORDER, vectorize_features

logger = logging.getLogger(__name__)


class OnnxModelRunner:
    """Manages ONNX Runtime sessions for anomaly detection and signal classification."""

    def __init__(
        self,
        model_dir: Path,
        anomaly_model_filename: str,
        classifier_model_filename: str,
        metadata_filename: str = "metadata.json",
    ) -> None:
        self.model_dir = model_dir
        self.anomaly_model_name = anomaly_model_filename
        self.classifier_model_name = classifier_model_filename
        self.metadata_path = model_dir / metadata_filename

        self._anomaly_session: ort.InferenceSession | None = None
        self._classifier_session: ort.InferenceSession | None = None
        self.metadata: dict[str, Any] = {}
        self.feature_order: tuple[str, ...] = WALLET_FEATURE_ORDER
        self.signal_labels: tuple[str, ...] = SIGNAL_LABELS

    def load(self) -> None:
        """Load ONNX sessions and model metadata from disk."""
        if self.metadata_path.exists():
            self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.feature_order = tuple(
                self.metadata.get("wallet_feature_order", WALLET_FEATURE_ORDER)
            )
            self.signal_labels = tuple(self.metadata.get("signal_labels", SIGNAL_LABELS))

        anom_path = self.model_dir / self.anomaly_model_name
        if anom_path.exists():
            self._anomaly_session = ort.InferenceSession(
                str(anom_path), providers=["CPUExecutionProvider"]
            )
            logger.info("Loaded anomaly ONNX model from %s", anom_path)
        else:
            logger.warning(
                "Anomaly ONNX model not found at %s; using heuristic fallback.", anom_path
            )

        clf_path = self.model_dir / self.classifier_model_name
        if clf_path.exists():
            self._classifier_session = ort.InferenceSession(
                str(clf_path), providers=["CPUExecutionProvider"]
            )
            logger.info("Loaded classifier ONNX model from %s", clf_path)
        else:
            logger.warning(
                "Classifier ONNX model not found at %s; using heuristic fallback.", clf_path
            )

    @property
    def is_ready(self) -> bool:
        """Return True when the primary anomaly ONNX model is loaded."""
        return self._anomaly_session is not None

    def predict_wallet(
        self, features: dict[str, float]
    ) -> tuple[float, str, float, dict[str, float]]:
        """Run anomaly detection and predictive classification on wallet features.

        Returns:
            (anomaly_score, predicted_signal, signal_confidence, class_probabilities)
        """
        x = vectorize_features(features, self.feature_order)

        if self._anomaly_session is not None:
            input_name = self._anomaly_session.get_inputs()[0].name
            outputs = self._anomaly_session.run(None, {input_name: x})
            raw_score = np.asarray(outputs[1]).reshape(-1)
            anomaly_score = float(normalize_anomaly_score(raw_score)[0])
        else:
            z = abs(float(features.get("tx_value_zscore_30d", 0.0)))
            anomaly_score = float(min(0.99, max(0.01, 1.0 / (1.0 + np.exp(-(z - 2.5))))))

        if self._classifier_session is not None:
            clf_input = self._classifier_session.get_inputs()[0].name
            clf_outputs = self._classifier_session.run(None, {clf_input: x})
            probs = np.asarray(clf_outputs[1], dtype=np.float32)[0]
            prob_map = {
                label: round(float(probs[idx]), 4) for idx, label in enumerate(self.signal_labels)
            }
            best_idx = int(np.argmax(probs))
            predicted_signal = self.signal_labels[best_idx]
            signal_confidence = float(probs[best_idx])
        else:
            predicted_signal = "POTENTIAL_SELL_PRESSURE" if anomaly_score >= 0.7 else "NORMAL"
            signal_confidence = round(max(anomaly_score, 1.0 - anomaly_score), 4)
            prob_map = {predicted_signal: signal_confidence}

        return round(anomaly_score, 4), predicted_signal, round(signal_confidence, 4), prob_map
