from __future__ import annotations

import hashlib
import io
import math
import shutil
from pathlib import Path

import mlflow.sklearn
import mlflow.xgboost
import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
import requests
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    PERMISSION_DENIED,
    RESOURCE_DOES_NOT_EXIST,
    UNAUTHENTICATED,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from gate.fakes import FakeRegistry
from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.mlops.gate.exceptions import (
    DatasetMismatchError,
    GateInputError,
    ProductionScoringError,
)
from guardian_layer.mlops.gate.pipeline import scoring
from guardian_layer.mlops.gate.pipeline.scoring import (
    ProductionScorer,
    load_test_split,
    logged_metrics,
    score,
)
from guardian_layer.mlops.gate.utils.schema import CandidateRef
from guardian_layer.models.processing import ModelMeta
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings

CLASSES = ("a", "b")
SETTINGS_CLASSES = get_settings().inference.classes
STUB_META = ModelMeta("none", 0.5, ("mean",), SETTINGS_CLASSES[:2], {}, None)


def stub_predict(features: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    """Scores 0.1, 0.9, 0.9, 0.9 and anomaly classes 1, 1, 1, 2."""
    return np.array(
        [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]
    )


def test_score_matches_training_definition() -> None:
    labels = np.array([0, 0, 1, 2])
    f1, fpr = score(stub_predict, STUB_META, np.zeros((4, 1), np.float32), labels)
    predictions = [0, 1, 1, 2]
    expected = f1_score(
        labels, predictions, average="macro", labels=[0, 1, 2], zero_division=0
    )
    assert fpr == 0.5
    assert f1 == pytest.approx(expected)


def test_score_without_normal_rows_raises() -> None:
    with pytest.raises(GateInputError):
        score(
            stub_predict,
            STUB_META,
            np.zeros((4, 1), np.float32),
            np.array([1, 1, 2, 2]),
        )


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
    def __init__(self, payload: bytes = PAYLOAD) -> None:
        self.payload = payload

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:  # noqa: N803
        Path(Filename).write_bytes(self.payload)


class MetaRegistry(FakeRegistry):
    """Serves `meta_dir` as the production run's training/model folder."""

    def __init__(self, meta_dir: Path | None = None) -> None:
        super().__init__()
        self.meta_dir = meta_dir

    def download_artifacts(
        self, run_id: str, path: str, dst_path: str | None = None
    ) -> str:
        target = Path(dst_path or ".") / "model"
        if self.meta_dir is None:
            target.mkdir(parents=True, exist_ok=True)
        else:
            shutil.copytree(self.meta_dir, target)
        return str(target)


class MissingModelRegistry(FakeRegistry):
    def download_artifacts(
        self, run_id: str, path: str, dst_path: str | None = None
    ) -> str:
        raise MlflowException(f"no artifact {run_id}/{path}")


class SavedModel:
    """A fake `models:/` download: saves `model` with its MLflow flavor."""

    def __init__(self, model: object, flavor: str = "xgboost") -> None:
        self.model = model
        self.flavor = flavor
        self.uris: list[str] = []

    def __call__(self, uri: str, dst: Path) -> Path:
        self.uris.append(uri)
        if self.flavor == "xgboost":
            mlflow.xgboost.save_model(self.model, str(dst))
        else:
            mlflow.sklearn.save_model(self.model, str(dst))
        return dst


def _no_sleep(seconds: float) -> None:
    pass


def _no_download(uri: str, dst: Path) -> Path:
    raise MlflowException(f"no model at {uri}")


def _scorer(
    tmp_path: Path,
    registry: FakeRegistry | None = None,
    download: scoring.Download = _no_download,
    payload: bytes = PAYLOAD,
    attempts: int = 3,
) -> ProductionScorer:
    registry = registry or MetaRegistry()
    registry.add_version(PROD.model_name, PROD.version, {}, run_id="prod-run")
    registry.run_metrics["prod-run"] = {
        "f1_macro": 0.8,
        "fpr": 0.1,
        "model_size_mb": 2.0,
    }
    return ProductionScorer(
        registry,
        FakeS3(payload),
        tmp_path / "cache",
        attempts,
        download,
        sleep=_no_sleep,
    )


def _refuse_meta(directory: Path) -> ModelMeta:
    raise ValueError("model was trained on features PreProcess no longer writes")


def test_production_with_stale_meta_raises_scoring_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(scoring, "read_meta", _refuse_meta)
    good_hash = hashlib.sha256(PAYLOAD).hexdigest()
    with pytest.raises(ProductionScoringError):
        _scorer(tmp_path).metrics(PROD, "s3://datasets/d.parquet", good_hash)


def test_model_without_meta_file_raises_scoring_error(tmp_path: Path) -> None:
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


# a real production model: section 4's features, the classes settings.yaml lists
KEYS = PreProcess().feature_keys("none")


def _trained(tmp_path: Path) -> tuple[BaselineModel, Path, bytes]:
    """A fitted model, its training/model folder (meta.json) and a test split."""
    rng = np.random.default_rng(0)
    class_count = len(SETTINGS_CLASSES) + 1
    labels = np.arange(300) % class_count
    features = rng.normal(0.0, 0.1, (300, len(KEYS)))
    features[:, 0] += labels  # separable, so the scores are not all equal
    model = BaselineModel.fit(features, labels, "none", 0.5, KEYS, SETTINGS_CLASSES)
    meta_dir = tmp_path / "saved"
    model.save(meta_dir)
    names = ("normal", *(str(name) for name in SETTINGS_CLASSES))
    frame = pl.DataFrame(
        {
            **{f"feat_{key}": features[:, i] for i, key in enumerate(KEYS)},
            "label": [names[label] for label in labels],
            "split": ["test"] * 300,
        }
    )
    buffer = io.BytesIO()
    frame.write_parquet(buffer)
    return model, meta_dir, buffer.getvalue()


def test_rescores_production_through_its_mlflow_flavor(tmp_path: Path) -> None:
    model, meta_dir, payload = _trained(tmp_path)
    download = SavedModel(model.classifier)
    scorer = _scorer(tmp_path, MetaRegistry(meta_dir), download, payload)
    metrics = scorer.metrics(
        PROD, "s3://datasets/d.parquet", hashlib.sha256(payload).hexdigest()
    )
    assert download.uris == ["models:/guardian-short/1"]
    # the same numbers BaselineModel itself gives on those rows
    dataset = tmp_path / "check.parquet"
    dataset.write_bytes(payload)
    features, labels = load_test_split(
        dataset, KEYS, tuple(str(name) for name in SETTINGS_CLASSES)
    )
    meta = ModelMeta("none", model.threshold, KEYS, SETTINGS_CLASSES, {}, None)
    expected = score(model.classifier.predict_proba, meta, features, labels)
    assert metrics.fpr == pytest.approx(expected[1])
    assert metrics.f1_macro == pytest.approx(expected[0])
    assert metrics.model_size_mb == 2.0


def test_flavor_without_a_loader_raises_scoring_error(tmp_path: Path) -> None:
    _, meta_dir, payload = _trained(tmp_path)
    sklearn_model = LogisticRegression().fit([[0.0], [1.0]], [0, 1])
    scorer = _scorer(
        tmp_path, MetaRegistry(meta_dir), SavedModel(sklearn_model, "sklearn"), payload
    )
    with pytest.raises(ProductionScoringError, match="flavor"):
        scorer.metrics(
            PROD, "s3://datasets/d.parquet", hashlib.sha256(payload).hexdigest()
        )


class FlakyDownload:
    """Fails `failures` times with a dropped connection, then saves `model`."""

    def __init__(self, model: object, failures: int) -> None:
        self.saved = SavedModel(model)
        self.failures = failures
        self.calls = 0

    def __call__(self, uri: str, dst: Path) -> Path:
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("connection reset")
        return self.saved(uri, dst)


def test_retries_a_dropped_download_then_scores(tmp_path: Path) -> None:
    model, meta_dir, payload = _trained(tmp_path)
    download = FlakyDownload(model.classifier, failures=1)
    scorer = _scorer(tmp_path, MetaRegistry(meta_dir), download, payload)
    metrics = scorer.metrics(
        PROD, "s3://datasets/d.parquet", hashlib.sha256(payload).hexdigest()
    )
    assert download.calls == 2
    assert metrics.model_size_mb == 2.0


def test_gives_up_after_attempts(tmp_path: Path) -> None:
    model, meta_dir, payload = _trained(tmp_path)
    download = FlakyDownload(model.classifier, failures=10)
    scorer = _scorer(tmp_path, MetaRegistry(meta_dir), download, payload, attempts=3)
    with pytest.raises(ProductionScoringError):
        scorer.metrics(
            PROD, "s3://datasets/d.parquet", hashlib.sha256(payload).hexdigest()
        )
    assert download.calls == 3


def test_permanent_error_is_not_retried(tmp_path: Path) -> None:
    _, meta_dir, payload = _trained(tmp_path)
    sklearn_model = LogisticRegression().fit([[0.0], [1.0]], [0, 1])
    download = SavedModel(sklearn_model, "sklearn")
    scorer = _scorer(tmp_path, MetaRegistry(meta_dir), download, payload)
    with pytest.raises(ProductionScoringError, match="flavor"):
        scorer.metrics(
            PROD, "s3://datasets/d.parquet", hashlib.sha256(payload).hexdigest()
        )
    assert len(download.uris) == 1


def _http_error(status: int) -> requests.HTTPError:
    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status}", response=response)


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        (ConnectionError("reset"), True),
        (TimeoutError("slow"), True),
        (_http_error(503), True),
        (MlflowException("boom", error_code=INTERNAL_ERROR), True),
        (FileNotFoundError("meta.json"), False),
        (_http_error(404), False),
        (_http_error(403), False),
        (MlflowException("gone", error_code=RESOURCE_DOES_NOT_EXIST), False),
        (MlflowException("no", error_code=PERMISSION_DENIED), False),
        (MlflowException("who", error_code=UNAUTHENTICATED), False),
    ],
)
def test_is_transient(error: BaseException, transient: bool) -> None:
    assert scoring.is_transient(error) is transient
