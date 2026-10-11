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
IntArray = npt.NDArray[np.int64]


class BaselineModel:
    """Multiclass classifier: class 0 = normal, class i = classes[i - 1]."""

    def __init__(
        self, classifier: XGBClassifier, method: str, threshold: float
    ) -> None:
        self.classifier = classifier
        self.method = method
        self.threshold = threshold
        self.keys = PreProcess().feature_keys(method)
        # the anomaly labels the model can name, from config/settings.yaml
        self.classes = get_settings().inference.classes

    @classmethod
    def fit(
        cls,
        features: Array,
        labels: IntArray | BoolArray,
        method: str | None = None,
        threshold: float | None = None,
        seed: int = 0,
    ) -> "BaselineModel":
        """Train on rows whose columns are feature_keys(method).

        ``labels`` holds one class index per row: 0 for normal, i for classes[i - 1].
        """
        settings = get_settings()
        if method is None:
            method = settings.preprocess.default_method
        if threshold is None:
            threshold = settings.inference.default_threshold
        if features.shape[1] != len(PreProcess().feature_keys(method)):
            raise ValueError("features must have one column per feature_keys(method)")
        class_count = len(settings.inference.classes) + 1  # plus normal
        indices = labels.astype(np.int64)
        # checked here: XGBoost would train on fewer classes without complaining, and
        # every later class index would then point at the wrong label
        if set(np.unique(indices).tolist()) != set(range(class_count)):
            raise ValueError(
                f"training labels must hold every class from 0 to {class_count - 1}"
            )
        # balanced weights: each class counts the same in total (faults are rare)
        counts = np.bincount(indices, minlength=class_count)
        weights = len(indices) / (class_count * counts[indices])
        classifier = XGBClassifier(random_state=seed).fit(
            features, indices, sample_weight=weights
        )
        return cls(classifier, method, threshold)

    def predict(self, features: Array) -> tuple[Array, IntArray]:
        """Per row: the anomaly score and the most likely anomaly class index.

        The score is 1 - P(normal) (0-1; not calibrated, classes are reweighted). The
        class index is 1-based (classes[i - 1]) and never 0: it answers "which anomaly,
        if it is one", and the threshold on the score decides whether it is one.
        """
        probabilities = np.asarray(
            self.classifier.predict_proba(features), dtype=np.float64
        )
        scores = 1.0 - probabilities[:, 0]
        classes = probabilities[:, 1:].argmax(axis=1).astype(np.int64) + 1
        return scores, classes

    def score(self, features: Array) -> Array:
        """Anomaly score per row, 1 - P(normal)."""
        return self.predict(features)[0]

    def classify(self, features: Array) -> IntArray:
        """Most likely anomaly class index per row (1-based: classes[i - 1])."""
        return self.predict(features)[1]

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        files = get_settings().inference
        self.classifier.save_model(directory / files.model_file)
        meta = {
            "method": self.method,
            "threshold": self.threshold,
            "keys": list(self.keys),
            "classes": list(self.classes),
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
        # .get: a model saved before #55 has no classes and is binary
        if meta.get("classes") != list(model.classes):
            raise ValueError(
                "model was trained on different classes than settings.yaml lists "
                "now; retrain it"
            )
        model.classifier.load_model(directory / files.model_file)
        return model
