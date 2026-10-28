"""Inference service: each sensor's window features in, one verdict per sensor out."""

from pathlib import Path

import numpy as np

from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.schema import Verdict


class AnomalyDetector:
    """Score the processed window of every sensor with the baseline model, or with
    the short-window model when the sensor sends readings fast enough for it."""

    def __init__(
        self,
        model: BaselineModel,
        short_model: BaselineModel | None = None,
        min_rate: float | None = None,
    ) -> None:
        if short_model is not None and short_model.window_seconds is None:
            raise ValueError(
                "the short-window model needs its window_seconds to count rates"
            )
        self.model = model
        self.short_model = short_model
        # readings per second from which a sensor goes to the short-window model
        self.min_rate = (
            get_settings().inference.short_window_min_rate
            if min_rate is None
            else min_rate
        )

    @classmethod
    def from_directory(cls, directory: Path) -> "AnomalyDetector":
        return cls(BaselineModel.load(directory))

    @classmethod
    def from_directories(cls, default_dir: Path, short_dir: Path) -> "AnomalyDetector":
        return cls(BaselineModel.load(default_dir), BaselineModel.load(short_dir))

    def is_short(self, row: dict[str, float]) -> bool:
        """Whether the sensor's window is fast enough for the short-window model."""
        if self.short_model is None or self.short_model.window_seconds is None:
            return False
        rate = row["sample_count"] / self.short_model.window_seconds
        return rate >= self.min_rate

    def predict_features(
        self, features: dict[str, dict[str, float]]
    ) -> dict[str, Verdict]:
        """Verdicts from per-sensor feature rows (a missing feature raises), in the
        rows' order."""
        fast = {s for s in features if self.is_short(features[s])}
        slow = [s for s in features if s not in fast]
        verdicts = self.verdicts(self.model, features, slow)
        if self.short_model is not None:
            short = [s for s in features if s in fast]
            verdicts |= self.verdicts(self.short_model, features, short)
        return {sensor_id: verdicts[sensor_id] for sensor_id in features}

    def verdicts(
        self,
        model: BaselineModel,
        features: dict[str, dict[str, float]],
        sensor_ids: list[str],
    ) -> dict[str, Verdict]:
        """One model's verdicts for these sensors."""
        if not sensor_ids:
            return {}
        rows = np.array(
            [[features[s][key] for key in model.keys] for s in sensor_ids],
            dtype=np.float64,
        )
        scores, classes = model.predict(rows)
        return {
            sensor_id: Verdict(
                sensor_id,
                float(score),
                # the score decides whether it is an anomaly, at the threshold of the
                # sensor's sampling rate; the class says which
                model.classes[int(index) - 1]
                if score > model.threshold_for(features[sensor_id]["sample_count"])
                else None,
            )
            for sensor_id, score, index in zip(sensor_ids, scores, classes, strict=True)
        }
