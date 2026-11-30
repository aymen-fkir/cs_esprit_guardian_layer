"""Label feature rows with a configured BaselineModel (#140)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from guardian_layer.ai.dataset_builder.schema import LabeledRow, WindowRow
from guardian_layer.ai.inference.model import BaselineModel


class Labeler(Protocol):
    model_name: str
    model_version: str

    @property
    def keys(self) -> list[str]: ...

    def label(self, rows: list[WindowRow]) -> list[LabeledRow]: ...


class StubLabeler:
    """Deterministic labeler for unit tests (no model files required)."""

    def __init__(
        self,
        *,
        model_name: str = "stub",
        model_version: str = "stub-v1",
        keys: list[str] | None = None,
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.keys = keys if keys is not None else ["f1", "f2", "sample_count"]

    def label(self, rows: list[WindowRow]) -> list[LabeledRow]:
        out: list[LabeledRow] = []
        for row in rows:
            # even window ids → normal; odd → anomaly (stable for tests)
            is_anomaly = row.id % 2 == 1
            out.append(
                LabeledRow(
                    window=row,
                    score=0.9 if is_anomaly else 0.1,
                    label="sensor_malfunction" if is_anomaly else "normal",
                    model_name=self.model_name,
                    model_version=self.model_version,
                )
            )
        return out


class BaselineModelLabeler:
    """Wraps disk BaselineModel; records model_name + model_version."""

    def __init__(
        self, model: BaselineModel, model_name: str, model_version: str
    ) -> None:
        self.model = model
        self.model_name = model_name
        self.model_version = model_version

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
