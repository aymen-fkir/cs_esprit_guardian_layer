"""Label feature rows with a model (#140); the build step uses the production
model from MLflow (#194)."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from guardian_layer.ai.dataset_builder.schema import LabeledRow, WindowRow
from guardian_layer.ai.inference.model import BaselineModel, anomaly_scores
from guardian_layer.mlops.model_loading.schema import Predictor
from guardian_layer.models.processing import ModelMeta


def model_version_of(directory: Path) -> str:
    """A short hash of a model folder's files: it changes only when the model does.

    Model folders carry no version of their own, so the files are the version.
    """
    digest = hashlib.sha256()
    for path in sorted(directory.iterdir()):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:12]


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


class BaselineModelLabeler(Labeler):
    """Wraps disk BaselineModel; records model_name + model_version."""

    def __init__(
        self, model: BaselineModel, model_name: str, model_version: str
    ) -> None:
        if model.window_seconds is None:
            raise ValueError(f"model {model_name} records no window_seconds")
        super().__init__(model_name, model_version, model.window_seconds)
        self.model = model

    @property
    def keys(self) -> list[str]:
        return list(self.model.keys)

    @classmethod
    def from_directory(
        cls, directory: Path, *, model_name: str, model_version: str
    ) -> BaselineModelLabeler:
        return cls(BaselineModel.load(directory), model_name, model_version)

    def label(self, rows: list[WindowRow]) -> list[LabeledRow]:
        if not rows:
            return []
        matrix = np.array(
            [[float(row.features[key]) for key in self.model.keys] for row in rows],
            dtype=np.float64,
        )
        scores, classes = self.model.predict(matrix)
        out: list[LabeledRow] = []
        for row, score, class_index in zip(rows, scores, classes, strict=True):
            sample_count = float(row.features.get("sample_count", 0.0))
            threshold = self.model.threshold_for(sample_count)
            if float(score) > threshold:
                label = str(self.model.classes[int(class_index) - 1])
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
