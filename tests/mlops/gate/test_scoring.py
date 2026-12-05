from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from mlflow.exceptions import MlflowException
from sklearn.metrics import f1_score

from gate.fakes import FakeRegistry
from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.mlops.gate.exceptions import (
    DatasetMismatchError,
    GateInputError,
    ProductionScoringError,
)
from guardian_layer.mlops.gate.schema import CandidateRef
from guardian_layer.mlops.gate.scoring import (
    ProductionScorer,
    load_test_split,
    logged_metrics,
    score,
)

CLASSES = ("a", "b")


class StubModel:
    threshold = 0.5
    classes = CLASSES

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scores = np.array([0.1, 0.9, 0.9, 0.9])
        classes = np.array([1, 1, 1, 2])
        return scores, classes


def test_score_matches_training_definition() -> None:
    labels = np.array([0, 0, 1, 2])
    f1, fpr = score(StubModel(), np.zeros((4, 1)), labels)  # type: ignore[arg-type]
    predictions = [0, 1, 1, 2]
    expected = f1_score(
        labels, predictions, average="macro", labels=[0, 1, 2], zero_division=0
    )
    assert fpr == 0.5
    assert f1 == pytest.approx(expected)


def test_score_without_normal_rows_raises() -> None:
    with pytest.raises(GateInputError):
        score(StubModel(), np.zeros((4, 1)), np.array([1, 1, 2, 2]))  # type: ignore[arg-type]


def _write_split(path: Path, labels: list[str]) -> Path:
    pl.DataFrame(
        {
            "feat_mean": [1.0, 2.0, 3.0, 4.0],
            "label": labels,
            "split": ["train", "test", "train", "test"],
            "feat_std": [10.0, 20.0, 30.0, 40.0],
        }
    ).write_parquet(path)
    return path


def test_load_test_split_uses_only_test_rows_and_key_order(tmp_path: Path) -> None:
    path = _write_split(tmp_path / "d.parquet", ["normal", "a", "b", "b"])
    features, labels = load_test_split(path, ("std", "mean"), CLASSES)
    assert features.tolist() == [[20.0, 2.0], [40.0, 4.0]]
    assert labels.tolist() == [1, 2]


def test_load_test_split_unknown_label_raises(tmp_path: Path) -> None:
    path = _write_split(tmp_path / "d.parquet", ["normal", "zzz", "a", "a"])
    with pytest.raises(GateInputError):
        load_test_split(path, ("mean",), CLASSES)


def test_load_test_split_missing_column_raises(tmp_path: Path) -> None:
    path = _write_split(tmp_path / "d.parquet", ["normal", "a", "a", "a"])
    with pytest.raises(GateInputError):
        load_test_split(path, ("max",), CLASSES)


@pytest.mark.parametrize(
    "metrics",
    [
        {"fpr": 0.1, "model_size_mb": 1.0},
        {"f1_macro": math.nan, "fpr": 0.1, "model_size_mb": 1.0},
        {"f1_macro": 0.8, "fpr": math.inf, "model_size_mb": 1.0},
    ],
)
def test_logged_metrics_missing_or_nan_raises(metrics: dict[str, float]) -> None:
    registry = FakeRegistry(run_metrics={"r1": metrics})
    with pytest.raises(GateInputError):
        logged_metrics(registry, "r1")


def test_logged_metrics_reads_the_three_metrics() -> None:
    registry = FakeRegistry(
        run_metrics={"r1": {"f1_macro": 0.8, "fpr": 0.1, "model_size_mb": 2.0, "x": 1}}
    )
    metrics = logged_metrics(registry, "r1")
    assert (metrics.f1_macro, metrics.fpr, metrics.model_size_mb) == (0.8, 0.1, 2.0)


PAYLOAD = b"dataset"
PROD = CandidateRef("guardian-short", "1")


class FakeS3:
    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:  # noqa: N803
        Path(Filename).write_bytes(PAYLOAD)


class ModelRegistry(FakeRegistry):
    def download_artifacts(
        self, run_id: str, path: str, dst_path: str | None = None
    ) -> str:
        target = Path(dst_path or ".") / "model"
        target.mkdir(parents=True, exist_ok=True)
        return str(target)


class MissingModelRegistry(FakeRegistry):
    def download_artifacts(
        self, run_id: str, path: str, dst_path: str | None = None
    ) -> str:
        raise MlflowException(f"no artifact {run_id}/{path}")


def _scorer(tmp_path: Path, registry: FakeRegistry | None = None) -> ProductionScorer:
    registry = registry or ModelRegistry()
    registry.add_version(PROD.model_name, PROD.version, {}, run_id="prod-run")
    registry.run_metrics["prod-run"] = {
        "f1_macro": 0.8,
        "fpr": 0.1,
        "model_size_mb": 2.0,
    }
    return ProductionScorer(registry, FakeS3(), tmp_path / "cache")


def _refuse_load(cls: type[BaselineModel], directory: Path) -> BaselineModel:
    raise ValueError("model was trained on features PreProcess no longer writes")


def test_unloadable_production_raises_scoring_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(BaselineModel, "load", classmethod(_refuse_load))
    good_hash = hashlib.sha256(PAYLOAD).hexdigest()
    with pytest.raises(ProductionScoringError):
        _scorer(tmp_path).metrics(PROD, "s3://datasets/d.parquet", good_hash)


def _missing_meta_key(cls: type[BaselineModel], directory: Path) -> BaselineModel:
    raise KeyError("keys")


def test_model_without_meta_key_raises_scoring_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(BaselineModel, "load", classmethod(_missing_meta_key))
    good_hash = hashlib.sha256(PAYLOAD).hexdigest()
    with pytest.raises(ProductionScoringError):
        _scorer(tmp_path).metrics(PROD, "s3://datasets/d.parquet", good_hash)


def test_missing_model_artifact_raises_scoring_error(tmp_path: Path) -> None:
    good_hash = hashlib.sha256(PAYLOAD).hexdigest()
    scorer = _scorer(tmp_path, MissingModelRegistry())
    with pytest.raises(ProductionScoringError):
        scorer.metrics(PROD, "s3://datasets/d.parquet", good_hash)


def test_bad_dataset_hash_is_not_a_scoring_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetMismatchError):
        _scorer(tmp_path).metrics(PROD, "s3://datasets/d.parquet", "0" * 64)
