"""Triton export against a running validation Triton and MLflow (#144). Skipped
unless MLFLOW_TRACKING_URI and TRITON_VALIDATE_URL are set, because CI has neither;
docs/triton-export.md shows how to run them. The test data is a local Parquet file,
read with no storage options."""

import os
import uuid
from collections.abc import Iterator
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import httpx
import numpy as np
import polars as pl
import pytest
from mlflow.tracking import MlflowClient
from xgboost import XGBClassifier

import mlflow
from guardian_layer.mlops.model_loading.exceptions import UnreadableModelError
from guardian_layer.mlops.model_loading.load import download_artifacts
from guardian_layer.mlops.triton.client import triton_client
from guardian_layer.mlops.triton.exceptions import PredictionMismatchError
from guardian_layer.mlops.triton.export import build_dependencies
from guardian_layer.mlops.triton.exporters.fil import FilExporter
from guardian_layer.mlops.triton.pipeline.formats import XgboostUbj
from guardian_layer.mlops.triton.pipeline.model_config import ModelConfigRenderer
from guardian_layer.mlops.triton.pipeline.source import ModelSource
from guardian_layer.mlops.triton.schema import SourceModel
from guardian_layer.utils.config import TritonExportSettings
from mlflow import xgboost as mlflow_xgboost

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "")
TRITON_URL = os.environ.get("TRITON_VALIDATE_URL", "")

pytestmark = pytest.mark.skipif(
    not (TRACKING_URI and TRITON_URL),
    reason="needs MLflow and triton-validate (docs/triton-export.md)",
)

FEATURES = 4
CLASSES = 3


def dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """600 rows, 3 classes; the first 400 train, the rest test."""
    rng = np.random.default_rng(7)
    features = rng.normal(size=(600, FEATURES)).astype(np.float32)
    features[::17, 2] = np.nan  # missing values travel as NaN
    labels = (features[:, 0] > 0).astype(int) + (features[:, 1] > 0.5).astype(int)
    start = datetime(2026, 1, 1)
    pl.DataFrame(
        {f"feat_{i}": features[:, i] for i in range(FEATURES)}
        | {
            "label": labels,
            "split": ["train"] * 400 + ["test"] * 200,
            "window_end": [start + timedelta(minutes=i) for i in range(600)],
        }
    ).write_parquet(path)
    return features[:400], labels[:400]


@pytest.fixture(scope="module")
def registered() -> Iterator[str]:
    """A registered model name; each `version` call adds a version to it."""
    name = f"triton_live_{uuid.uuid4().hex[:8]}"
    yield name
    MlflowClient().delete_registered_model(name)


def register(
    name: str, folder: Path, shuffle: bool = False
) -> tuple[str, XGBClassifier]:
    parquet = folder / f"{uuid.uuid4().hex}.parquet"
    features, labels = dataset(parquet)
    if shuffle:
        labels = np.random.default_rng(1).permutation(labels)
    model = XGBClassifier(n_estimators=20, max_depth=3).fit(features, labels)
    with mlflow.start_run():
        mlflow.set_tag("dataset_uri", str(parquet))
        # the export copies the run's meta.json next to the model (#194)
        mlflow.log_text("{}", "training/model/meta.json")
        info = mlflow_xgboost.log_model(model, name="model", registered_model_name=name)
    return str(info.registered_model_version), model


def settings() -> TritonExportSettings:
    return TritonExportSettings(
        validation_url=TRITON_URL, sample_rows=100, min_rows_per_class=5
    )


@pytest.fixture
def exporter() -> Iterator[FilExporter]:
    """The FIL exporter wired to the live MLflow and triton-validate."""
    config = settings()
    with triton_client(
        config.validation_url,
        config.request_timeout_s,
        config.retries,
        config.backoff_s,
        config.load_timeout_s,
    ) as triton:
        yield FilExporter(
            build_dependencies(config, "meta.json", {}, triton, MlflowClient())
        )


def with_source(exporter: FilExporter, source: ModelSource) -> FilExporter:
    return FilExporter(replace(exporter.deps, source=source))


def tags(name: str, version: str) -> dict[str, str]:
    return MlflowClient().get_model_version(name, version).tags


def test_export_validates_and_publishes(
    registered: str, tmp_path: Path, exporter: FilExporter
) -> None:
    version, _ = register(registered, tmp_path)
    result = exporter.export(registered, version)
    assert result.reused is False
    version_tags = tags(registered, version)
    assert version_tags["triton_export"] == "validated"
    export_path = version_tags["triton_export_path"]
    assert result.artifact_uri.endswith(f"/{export_path}")
    run_id = MlflowClient().get_model_version(registered, version).run_id
    files = {
        f.path
        for root in (
            f"{export_path}/repository/{registered}",
            f"{export_path}/repository/{registered}/{version}",
            f"{export_path}/expected",
        )
        for f in MlflowClient().list_artifacts(run_id, root)
    }
    assert {
        f"{export_path}/repository/{registered}/config.pbtxt",
        f"{export_path}/repository/{registered}/{version}/model.ubj",
        f"{export_path}/expected/sample.parquet",
    } <= files


def test_rerun_is_noop(registered: str, tmp_path: Path, exporter: FilExporter) -> None:
    version, _ = register(registered, tmp_path)
    first = exporter.export(registered, version)
    second = exporter.export(registered, version)
    assert second.reused is True
    assert second.sha256 == first.sha256


def test_triton_keeps_the_rendered_config(registered: str) -> None:
    renderer = ModelConfigRenderer(1024)
    config = renderer.build("live_config", XgboostUbj(), FEATURES, CLASSES)
    model = XGBClassifier(n_estimators=5).fit(
        np.random.default_rng(0).normal(size=(60, FEATURES)), np.arange(60) % CLASSES
    )
    raw = bytes(model.get_booster().save_raw("ubj"))
    with triton_client(TRITON_URL, 30.0, 1, 0.5, 60.0) as triton:
        try:
            triton.load("live_config", renderer.to_json(config), {"1/model.ubj": raw})
            served = httpx.get(f"{TRITON_URL}/v2/models/live_config/config").json()
        finally:
            triton.unload("live_config")
    assert served["max_batch_size"] == 1024
    assert served["backend"] == "fil"
    assert served["input"][0]["dims"] == [FEATURES]
    assert served["output"][0]["dims"] == [CLASSES]
    assert {k: v["string_value"] for k, v in served["parameters"].items()} == {
        k: v["string_value"] for k, v in config["parameters"].items()
    }


class OtherClassifier(ModelSource):
    """Sends the real file to Triton; the MLflow side predicts with another model."""

    def __init__(self, source: ModelSource, other: XGBClassifier) -> None:
        super().__init__(source.client, source.dataset_uri_tag, source.download)
        self.other = other

    def fetch(self, model_name: str, version: str, workdir: Path) -> SourceModel:
        return replace(
            super().fetch(model_name, version, workdir),
            predict=self.other.predict_proba,
        )


def test_divergent_predictions_fail(
    registered: str, tmp_path: Path, exporter: FilExporter
) -> None:
    version, _ = register(registered, tmp_path)
    _, other = register(f"{registered}_other", tmp_path, shuffle=True)
    MlflowClient().delete_registered_model(f"{registered}_other")
    diverging = with_source(exporter, OtherClassifier(exporter.deps.source, other))
    with pytest.raises(PredictionMismatchError):
        diverging.export(registered, version)
    assert tags(registered, version)["triton_export"] == "failed"


def corrupt(uri: str, dst: Path) -> Path:
    folder = download_artifacts(uri, dst)
    (folder / "model.ubj").write_bytes(b"not a model")
    return folder


def test_corrupted_model_fails(
    registered: str, tmp_path: Path, exporter: FilExporter
) -> None:
    version, _ = register(registered, tmp_path)
    corrupted = with_source(
        exporter,
        ModelSource(MlflowClient(), "dataset_uri", "meta.json", download=corrupt),
    )
    with pytest.raises(UnreadableModelError):
        corrupted.export(registered, version)
    assert tags(registered, version)["triton_export"] == "failed"
