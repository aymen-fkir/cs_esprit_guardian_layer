"""The production model the build step labels with (#194)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from gate.fakes import FlakyDownload, MetaRegistry, SavedModel
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INTERNAL_ERROR, PERMISSION_DENIED
from sklearn.linear_model import LogisticRegression

from guardian_layer.ai.dataset_builder.schema import WindowRow
from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.mlops.exceptions import NoProductionModelError
from guardian_layer.mlops.gate.storage.lifecycle import CandidateLifecycle
from guardian_layer.mlops.gate.utils.schema import CandidateRef, LifecycleTags
from guardian_layer.mlops.model_loading.exceptions import UnsupportedFlavorError
from guardian_layer.mlops.model_loading.load import Download
from guardian_layer.mlops.orchestration import labeler as labeler_mod
from guardian_layer.mlops.orchestration.labeler import (
    ProductionLabelerSource,
    label_version,
    labeler_source,
)
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings

KEYS = PreProcess().feature_keys("none")
SETTINGS = get_settings()
MODEL = "short_window"


def _trained(tmp_path: Path) -> tuple[BaselineModel, Path]:
    """A fitted model and its saved training/model folder (meta.json, model.json)."""
    classes = SETTINGS.inference.classes
    labels = np.arange(60) % (len(classes) + 1)
    features = np.random.default_rng(0).normal(0.0, 0.1, (60, len(KEYS)))
    features[:, 0] += labels
    fitted = BaselineModel.fit(features, labels, "none", 0.5, KEYS, classes)
    model = BaselineModel(
        fitted.classifier, "none", 0.5, KEYS, classes, window_seconds=20.0
    )
    meta_dir = tmp_path / "saved"
    model.save(meta_dir)
    return model, meta_dir


def _registry(meta_dir: Path, production: str | None = "4") -> MetaRegistry:
    registry = MetaRegistry(meta_dir)
    registry.add_version(MODEL, "4", {}, run_id="prod-run")
    if production is not None:
        registry.aliases[MODEL] = {"production": production}
    return registry


def _source(
    registry: MetaRegistry, download: Download, attempts: int = 3
) -> ProductionLabelerSource:
    tags = LifecycleTags.from_settings(
        SETTINGS.mlflow, SETTINGS.comparison_gate, SETTINGS.triton_export
    )
    return ProductionLabelerSource(
        registry,
        CandidateLifecycle(registry, tags),
        "production",
        SETTINGS.inference.meta_file,
        attempts,
        download,
        sleep=_no_sleep,
    )


def _no_sleep(seconds: float) -> None:
    pass


def _row() -> WindowRow:
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return WindowRow(
        sensor_id="s1",
        window_start=start,
        window_end=start + timedelta(seconds=20),
        features={key: 0.0 for key in KEYS},
    )


def test_labeler_comes_from_the_version_holding_production(tmp_path: Path) -> None:
    model, meta_dir = _trained(tmp_path)
    download = SavedModel(model.classifier)
    registry = _registry(meta_dir)
    labeler = _source(registry, download).labeler_for(MODEL)
    assert (labeler.model_name, labeler.model_version) == (MODEL, "4")
    assert download.uris == [f"models:/{MODEL}/4"]
    assert registry.paths == ["training/model/meta.json"]  # never model.json
    assert labeler.window_seconds == 20.0
    [row] = labeler.label([_row()])  # the loaded model really predicts
    assert row.model_version == "4"


def test_no_production_version_raises(tmp_path: Path) -> None:
    model, meta_dir = _trained(tmp_path)
    registry = _registry(meta_dir, production=None)
    with pytest.raises(NoProductionModelError, match=MODEL):
        _source(registry, SavedModel(model.classifier)).labeler_for(MODEL)


def test_alias_server_error_is_not_no_production(tmp_path: Path) -> None:
    model, meta_dir = _trained(tmp_path)
    registry = _registry(meta_dir)
    registry.alias_error = MlflowException("down", INTERNAL_ERROR)
    with pytest.raises(MlflowException, match="down"):
        _source(registry, SavedModel(model.classifier)).labeler_for(MODEL)


def test_unregistered_model_is_no_production_model(tmp_path: Path) -> None:
    # MLflow's basic auth answers 403, not "not found", for an unknown model name
    model, _ = _trained(tmp_path)
    registry = MetaRegistry()
    registry.alias_error = MlflowException("Permission denied", PERMISSION_DENIED)
    with pytest.raises(NoProductionModelError, match="register and deploy one"):
        _source(registry, SavedModel(model.classifier)).labeler_for(MODEL)


def test_denied_access_to_a_model_is_raised(tmp_path: Path) -> None:
    # MLflow answers 403 to both lookups when the account may not read the model
    model, meta_dir = _trained(tmp_path)
    registry = _registry(meta_dir)
    registry.alias_error = MlflowException("Permission denied", PERMISSION_DENIED)
    registry.model_error = MlflowException("Permission denied", PERMISSION_DENIED)
    with pytest.raises(MlflowException, match="Permission denied"):
        _source(registry, SavedModel(model.classifier)).labeler_for(MODEL)


def test_dropped_download_is_retried_then_raised(tmp_path: Path) -> None:
    model, meta_dir = _trained(tmp_path)
    download = FlakyDownload(model.classifier, failures=10)
    with pytest.raises(ConnectionError):
        _source(_registry(meta_dir), download, attempts=3).labeler_for(MODEL)
    assert download.calls == 3


def test_dropped_download_is_retried_then_labels(tmp_path: Path) -> None:
    model, meta_dir = _trained(tmp_path)
    download = FlakyDownload(model.classifier, failures=1)
    labeler = _source(_registry(meta_dir), download).labeler_for(MODEL)
    assert (download.calls, labeler.model_version) == (2, "4")


def test_changed_meta_is_not_retried(tmp_path: Path) -> None:
    model, meta_dir = _trained(tmp_path)
    meta_file = meta_dir / SETTINGS.inference.meta_file
    meta = json.loads(meta_file.read_text())
    meta["keys"] = ["gone_key"]
    meta_file.write_text(json.dumps(meta))
    download = SavedModel(model.classifier)
    with pytest.raises(ValueError, match="retrain"):
        _source(_registry(meta_dir), download, attempts=3).labeler_for(MODEL)
    assert download.uris == []  # read_meta refused before the model download


def test_flavor_without_a_loader_is_not_retried(tmp_path: Path) -> None:
    _, meta_dir = _trained(tmp_path)
    sklearn_model = LogisticRegression().fit([[0.0], [1.0]], [0, 1])
    download = SavedModel(sklearn_model, "sklearn")
    with pytest.raises(UnsupportedFlavorError):
        _source(_registry(meta_dir), download, attempts=3).labeler_for(MODEL)
    assert len(download.uris) == 1


def test_labeler_source_is_wired_from_the_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, meta_dir = _trained(tmp_path)
    registry = _registry(meta_dir)
    monkeypatch.setattr(labeler_mod, "MlflowClient", lambda: registry)
    monkeypatch.setattr(labeler_mod, "download_artifacts", SavedModel(model.classifier))
    labeler = labeler_source(SETTINGS).labeler_for(MODEL)
    assert labeler.model_version == "4"  # read through comparison_gate's alias


def test_label_version_returns_the_single_version() -> None:
    assert label_version({MODEL}, {"4"}, MODEL) == "4"


def test_label_version_refuses_another_labeling_model() -> None:
    with pytest.raises(ValueError, match="long_window_24h"):
        label_version({"long_window_24h"}, {"4"}, MODEL)


def test_label_version_refuses_mixed_versions() -> None:
    with pytest.raises(ValueError, match="mixes"):
        label_version({MODEL}, {"3", "4"}, MODEL)


def test_label_version_refuses_a_pre_fix_file_hash() -> None:
    with pytest.raises(ValueError, match="rebuild"):
        label_version({MODEL}, {"9d1d95032af3"}, MODEL)


def test_label_version_refuses_the_old_model_name_version() -> None:
    with pytest.raises(ValueError, match="rebuild"):
        label_version({MODEL}, {MODEL}, MODEL)


def test_meta_for_reads_only_the_meta_of_that_version(tmp_path: Path) -> None:
    model, meta_dir = _trained(tmp_path)
    registry = _registry(meta_dir)
    download = SavedModel(model.classifier)
    meta = _source(registry, download).meta_for(CandidateRef(MODEL, "4"))
    assert meta.window_seconds == 20.0
    assert meta.keys == KEYS
    assert registry.paths == ["training/model/meta.json"]
    assert download.uris == []  # the weights are never needed for the reference


def test_meta_for_an_unregistered_version_downloads_nothing(tmp_path: Path) -> None:
    model, meta_dir = _trained(tmp_path)
    registry = _registry(meta_dir)  # no version "7"
    with pytest.raises(MlflowException, match="7"):
        _source(registry, SavedModel(model.classifier)).meta_for(
            CandidateRef(MODEL, "7")
        )
    assert registry.paths == []
