"""Inference service: each sensor's window features in, one verdict per sensor out."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from guardian_layer.ai.inference.model import BaselineModel


@dataclass(frozen=True)
class Verdict:
    sensor_id: str
    score: float  # anomaly score, 0-1
    anomalous: bool  # score above the model's threshold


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
        scores = self.model.score(rows)
        return {
            sensor_id: Verdict(
                sensor_id, float(score), bool(score > self.model.threshold)
            )
            for sensor_id, score in zip(sensor_ids, scores, strict=True)
        }
