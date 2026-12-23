"""Label feature rows with a model (#140); the build step uses the production
model from MLflow (#194)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from guardian_layer.ai.dataset_builder.schema import LabeledRow, WindowRow
from guardian_layer.ai.inference.model import anomaly_scores
from guardian_layer.mlops.model_loading.schema import Predictor
from guardian_layer.models.processing import ModelMeta


class Labeler(ABC):
    """Labels windows; records which model (name + version) gave the labels."""

    def __init__(
        self, model_name: str, model_version: str, window_seconds: float
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        # the window length the model was trained on: the dataset is cut to match
        self.window_seconds = window_seconds

    @property
    @abstractmethod
    def keys(self) -> list[str]:
        """Feature keys the labeler reads, in model order."""

    @abstractmethod
    def label(self, rows: list[WindowRow]) -> list[LabeledRow]:
        """One labeled row per input row, same order."""


class PredictorLabeler(Labeler):
    """Labels with a model loaded through its MLflow flavor and its meta.json,
    the way the comparison gate scores production (#194)."""

    def __init__(
        self, predict: Predictor, meta: ModelMeta, model_name: str, model_version: str
    ) -> None:
        if meta.window_seconds is None:
            raise ValueError(f"model {model_name} records no window_seconds")
        super().__init__(model_name, model_version, meta.window_seconds)
        self.predict = predict
        self.meta = meta

    @property
    def keys(self) -> list[str]:
        return list(self.meta.keys)

    def label(self, rows: list[WindowRow]) -> list[LabeledRow]:
        if not rows:
            return []
        matrix = np.array(
            [[float(row.features[key]) for key in self.meta.keys] for row in rows],
            dtype=np.float32,
        )
        scores, classes = anomaly_scores(self.predict(matrix))
        out: list[LabeledRow] = []
        for row, score, class_index in zip(rows, scores, classes, strict=True):
            sample_count = float(row.features.get("sample_count", 0.0))
            if float(score) > self.meta.threshold_for(sample_count):
                label = str(self.meta.classes[int(class_index) - 1])
            else:
                label = "normal"
            out.append(
                LabeledRow(
                    window=row,
                    score=float(score),
                    label=label,
                    model_name=self.model_name,
                    model_version=self.model_version,
                )
            )
        return out
