"""Isolation Forest anomaly detection model with ONNX export."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from ml_core.schemas import WALLET_FEATURE_ORDER


def normalize_anomaly_score(raw_decision_score: np.ndarray) -> np.ndarray:
    """Map IsolationForest decision_function scores to [0.0, 1.0].

    In scikit-learn / skl2onnx, negative decision scores indicate anomalies.
    A steep logistic transform maps negative scores -> (0.5, 1.0] and normal
    positive scores -> [0.0, 0.5).
    """
    clipped = np.clip(raw_decision_score, -10.0, 10.0)
    return 1.0 / (1.0 + np.exp(6.0 * clipped))


class AnomalyIsolationForest:
    """Unsupervised Isolation Forest pipeline with ONNX export support."""

    def __init__(
        self,
        contamination: float = 0.05,
        n_estimators: int = 150,
        random_state: int = 42,
        feature_order: Sequence[str] = WALLET_FEATURE_ORDER,
    ) -> None:
        self.feature_order = tuple(feature_order)
        self.pipeline = Pipeline(
            [
                ("scaler", RobustScaler()),
                (
                    "model",
                    IsolationForest(
                        n_estimators=n_estimators,
                        contamination=contamination,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    def fit(self, x_train: np.ndarray) -> "AnomalyIsolationForest":
        """Fit scaler and Isolation Forest on feature matrix (N, D)."""
        self.pipeline.fit(x_train.astype(np.float32))
        return self

    def raw_scores(self, x: np.ndarray) -> np.ndarray:
        """Return raw decision_function scores (higher = more normal, lower = anomaly)."""
        return self.pipeline.decision_function(x.astype(np.float32))

    def predict_anomaly_scores(self, x: np.ndarray) -> np.ndarray:
        """Return normalized anomaly scores in [0.0, 1.0]."""
        raw = self.raw_scores(x)
        return normalize_anomaly_score(raw)

    def export_onnx(self, output_path: Path, opset: int = 15) -> Path:
        """Export the fitted pipeline to ONNX format."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        initial_type = [("float_input", FloatTensorType([None, len(self.feature_order)]))]
        onnx_model = convert_sklearn(
            self.pipeline,
            initial_types=initial_type,
            target_opset={"": opset, "ai.onnx.ml": 3},
        )
        output_path.write_bytes(onnx_model.SerializeToString())
        return output_path
