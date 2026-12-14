"""Supervised predictive classifier for crypto market and wallet signals."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml_core.schemas import SIGNAL_LABELS, WALLET_FEATURE_ORDER


class PredictiveSignalClassifier:
    """Random Forest classifier predicting market/wallet signal probabilities."""

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 10,
        random_state: int = 42,
        feature_order: Sequence[str] = WALLET_FEATURE_ORDER,
        labels: Sequence[str] = SIGNAL_LABELS,
    ) -> None:
        self.feature_order = tuple(feature_order)
        self.labels = tuple(labels)
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        class_weight="balanced",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

    def fit(self, x_train: np.ndarray, y_train: np.ndarray) -> "PredictiveSignalClassifier":
        """Fit the classifier on integer-encoded signal labels."""
        self.pipeline.fit(x_train.astype(np.float32), y_train.astype(np.int64))
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Predict class probabilities of shape (N, num_classes)."""
        return self.pipeline.predict_proba(x.astype(np.float32))

    def export_onnx(self, output_path: Path, opset: int = 15) -> Path:
        """Export the fitted classifier pipeline to ONNX without ZipMap."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        initial_type = [("float_input", FloatTensorType([None, len(self.feature_order)]))]
        onnx_model = convert_sklearn(
            self.pipeline,
            initial_types=initial_type,
            target_opset={"": opset, "ai.onnx.ml": 3},
            options={id(self.pipeline): {"zipmap": False}},
        )
        output_path.write_bytes(onnx_model.SerializeToString())
        return output_path
