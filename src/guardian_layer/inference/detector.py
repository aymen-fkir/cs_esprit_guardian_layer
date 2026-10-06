"""Inference service: one 20 s window in, one verdict per sensor out."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from guardian_layer.inference.model import BaselineModel
from guardian_layer.preprocessing import Preprocessor
from guardian_layer.preprocessing.messages import Message


@dataclass(frozen=True)
class Verdict:
    sensor_id: str
    score: float  # anomaly probability, 0-1
    anomalous: bool  # score above the model's threshold


class AnomalyDetector:
    """Score the processed window of every sensor with the baseline model."""

    def __init__(self, model: BaselineModel) -> None:
        self.model = model
        self.preprocessor = Preprocessor(model.method)

    @classmethod
    def from_directory(cls, directory: Path) -> "AnomalyDetector":
        return cls(BaselineModel.load(directory))

    def predict_features(
        self, features: dict[str, dict[str, float]]
    ) -> dict[str, Verdict]:
        """Verdicts from Preprocessor.process output (a missing feature raises)."""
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

    def predict_window(self, window: list[Message]) -> dict[str, Verdict]:
        """Preprocess one 20 s window of raw messages, then score each sensor."""
        return self.predict_features(self.preprocessor.process(window))
