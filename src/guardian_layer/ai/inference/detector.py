"""Inference service: each sensor's window features in, one verdict per sensor out."""

from pathlib import Path

import numpy as np

from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.utils.schema import Verdict


class AnomalyDetector:
    """Score the processed window of every sensor with the baseline model."""

    def __init__(self, model: BaselineModel) -> None:
        self.model = model

    @classmethod
    def from_directory(cls, directory: Path) -> "AnomalyDetector":
        return cls(BaselineModel.load(directory))

    def predict_features(
        self, features: dict[str, dict[str, float]]
    ) -> dict[str, Verdict]:
        """Verdicts from per-sensor feature rows (a missing feature raises)."""
        if not features:
            return {}
        sensor_ids = list(features)
        rows = np.array(
            [[features[s][key] for key in self.model.keys] for s in sensor_ids],
            dtype=np.float64,
        )
        scores, classes = self.model.predict(rows)
        return {
            sensor_id: Verdict(
                sensor_id,
                float(score),
                # the score decides whether it is an anomaly, at the threshold of the
                # sensor's sampling rate; the class says which
                self.model.classes[int(index) - 1]
                if score > self.model.threshold_for(features[sensor_id]["sample_count"])
                else None,
            )
            for sensor_id, score, index in zip(sensor_ids, scores, classes, strict=True)
        }
