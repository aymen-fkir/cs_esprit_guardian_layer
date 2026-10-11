"""Baseline anomaly model: gradient-boosted trees on one sensor's window features."""

import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
from xgboost import XGBClassifier

from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings

Array = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class BaselineModel:
    """Binary classifier: 1 = the sensor gives abnormal results in this window."""

    def __init__(
        self, classifier: XGBClassifier, method: str, threshold: float
    ) -> None:
        self.classifier = classifier
        self.method = method
        self.threshold = threshold
        self.keys = PreProcess().feature_keys(method)

    @classmethod
    def fit(
        cls,
        features: Array,
        labels: BoolArray,
        method: str | None = None,
        threshold: float | None = None,
        seed: int = 0,
    ) -> "BaselineModel":
        """Train on rows whose columns are feature_keys(method)."""
        settings = get_settings()
        if method is None:
            method = settings.preprocess.default_method
        if threshold is None:
            threshold = settings.inference.default_threshold
        if features.shape[1] != len(PreProcess().feature_keys(method)):
            raise ValueError("features must have one column per feature_keys(method)")
        positives = int(labels.sum())
        if positives == 0 or positives == len(labels):
            raise ValueError("training labels must hold both classes")
        classifier = XGBClassifier(
            scale_pos_weight=(len(labels) - positives) / positives,
            random_state=seed,
        ).fit(features, labels.astype(int))
        return cls(classifier, method, threshold)

    def score(self, features: Array) -> Array:
        """Anomaly score per row (0-1; not calibrated, classes are reweighted)."""
        return np.asarray(self.classifier.predict_proba(features)[:, 1], np.float64)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        files = get_settings().inference
        self.classifier.save_model(directory / files.model_file)
        meta = {
            "method": self.method,
            "threshold": self.threshold,
            "keys": list(self.keys),
        }
        (directory / files.meta_file).write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, directory: Path) -> "BaselineModel":
        files = get_settings().inference
        meta = json.loads((directory / files.meta_file).read_text())
        model = cls(XGBClassifier(), meta["method"], meta["threshold"])
        if list(model.keys) != meta["keys"]:
            raise ValueError(
                "model was trained on different features than feature_keys() "
                "returns now; retrain it"
            )
        model.classifier.load_model(directory / files.model_file)
        return model
