from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from xgboost import XGBClassifier

from guardian_layer.ai.dataset_builder.pipeline.labeling import (
    BaselineModelLabeler,
    PredictorLabeler,
    model_version_of,
)
from guardian_layer.ai.dataset_builder.schema import WindowRow
from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.models.processing import ModelMeta
from guardian_layer.models.sensor import Anomalies


def _model_dir(path: Path, joblib: bytes = b"weights") -> Path:
    path.mkdir()
    (path / "meta.json").write_bytes(b'{"keys": ["f1"]}')
    (path / "model.joblib").write_bytes(joblib)
    return path


def test_model_version_same_files_same_version(tmp_path: Path) -> None:
    a = model_version_of(_model_dir(tmp_path / "a"))
    b = model_version_of(_model_dir(tmp_path / "b"))
    assert a == b
    assert len(a) == 12


def test_model_version_changes_with_a_byte(tmp_path: Path) -> None:
    a = model_version_of(_model_dir(tmp_path / "a", b"weights"))
    b = model_version_of(_model_dir(tmp_path / "b", b"weightz"))
    assert a != b


def test_model_version_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        model_version_of(tmp_path / "nope")


class _FixedProba(XGBClassifier):
    """Returns preset class probabilities instead of predicting."""

    def __init__(self, probabilities: list[list[float]]) -> None:
        super().__init__()
        self._probabilities = np.array(probabilities, dtype=np.float64)

    def predict_proba(self, *args: object, **kwargs: object) -> np.ndarray:
        return self._probabilities


def _labeler(
    probabilities: list[list[float]],
    *,
    rate_thresholds: dict[float, float] | None = None,
    window_seconds: float | None = 20.0,
) -> BaselineModelLabeler:
    model = BaselineModel(
        _FixedProba(probabilities),
        "none",
        0.5,
        ("mean", "sample_count"),
        (Anomalies.OUT_OF_RANGE, Anomalies.SPOOFED_DATA),
        rate_thresholds=rate_thresholds,
        window_seconds=window_seconds,
    )
    return BaselineModelLabeler(model, "m", "v1")


def _rows(count: int) -> list[WindowRow]:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return [
        WindowRow(
            sensor_id=f"s{i}",
            window_start=start,
            window_end=start + timedelta(seconds=20),
            features={"mean": 1.0, "sample_count": 20.0},
        )
        for i in range(count)
    ]


def test_labeler_names_the_class_only_above_the_threshold() -> None:
    # row 0: P(normal) 0.9 → score 0.1; row 1: score 0.9, most likely class 2
    labeler = _labeler([[0.9, 0.05, 0.05], [0.1, 0.2, 0.7]])
    labeled = labeler.label(_rows(2))
    assert [r.label for r in labeled] == ["normal", "spoofed_data"]
    assert [round(r.score, 6) for r in labeled] == [0.1, 0.9]
    assert {(r.model_name, r.model_version) for r in labeled} == {("m", "v1")}
    assert labeler.window_seconds == 20.0
    assert labeler.keys == ["mean", "sample_count"]


def test_labeler_uses_the_rate_threshold_of_the_window() -> None:
    # 20 readings in 20 s → 1 reading/s → threshold 0.95, so a 0.9 score is normal
    labeler = _labeler([[0.1, 0.2, 0.7]], rate_thresholds={1.0: 0.95})
    assert labeler.label(_rows(1))[0].label == "normal"


def test_labeler_of_no_rows_is_empty() -> None:
    assert _labeler([]).label([]) == []


def test_labeler_needs_the_model_window_length() -> None:
    with pytest.raises(ValueError, match="window_seconds"):
        _labeler([], window_seconds=None)


class _FixedPredict:
    """A loaded model's predict: returns preset class probabilities."""

    def __init__(self, probabilities: list[list[float]]) -> None:
        self.probabilities = np.array(probabilities, dtype=np.float64)
        self.inputs: list[np.ndarray] = []

    def __call__(self, features: np.ndarray) -> np.ndarray:
        self.inputs.append(features)
        return self.probabilities


def _meta(
    rate_thresholds: dict[float, float] | None = None,
    window_seconds: float | None = 20.0,
) -> ModelMeta:
    return ModelMeta(
        "none",
        0.5,
        ("sample_count", "mean"),
        (Anomalies.OUT_OF_RANGE, Anomalies.SPOOFED_DATA),
        rate_thresholds or {},
        window_seconds,
    )


def test_predictor_labeler_names_the_class_only_above_the_threshold() -> None:
    predict = _FixedPredict([[0.9, 0.05, 0.05], [0.1, 0.2, 0.7]])
    labeler = PredictorLabeler(predict, _meta(), "short_window", "4")
    labeled = labeler.label(_rows(2))
    assert [r.label for r in labeled] == ["normal", "spoofed_data"]
    assert [round(r.score, 6) for r in labeled] == [0.1, 0.9]
    assert {(r.model_name, r.model_version) for r in labeled} == {("short_window", "4")}
    assert (labeler.window_seconds, labeler.keys) == (20.0, ["sample_count", "mean"])
    # columns in the meta's key order, as the classifier was trained
    assert predict.inputs[0].tolist() == [[20.0, 1.0], [20.0, 1.0]]


def test_predictor_labeler_uses_the_rate_threshold() -> None:
    # 20 readings in 20 s = 1/s → threshold 0.95, so a 0.9 score is normal
    meta = _meta(rate_thresholds={1.0: 0.95})
    labeler = PredictorLabeler(_FixedPredict([[0.1, 0.2, 0.7]]), meta, "m", "4")
    assert labeler.label(_rows(1))[0].label == "normal"


def test_predictor_labeler_of_no_rows_is_empty() -> None:
    predict = _FixedPredict([])
    assert PredictorLabeler(predict, _meta(), "m", "4").label([]) == []
    assert predict.inputs == []


def test_predictor_labeler_needs_a_window() -> None:
    with pytest.raises(ValueError, match="window_seconds"):
        PredictorLabeler(_FixedPredict([]), _meta(window_seconds=None), "m", "1")
