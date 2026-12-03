"""TritonExporter: step order, no-op on validated, failure tagging (#144)."""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import pytest
from mlflow.exceptions import MlflowException

from guardian_layer.mlops.triton.exceptions import (
    MissingDatasetError,
    PredictionMismatchError,
    TritonUnavailableError,
)
from guardian_layer.mlops.triton.export import TritonExporter, build_exporter
from guardian_layer.mlops.triton.pipeline.model_config import ModelConfigRenderer
from guardian_layer.mlops.triton.schema import (
    Comparison,
    ExportSample,
    ModelFile,
    ModelRef,
    SourceModel,
    TritonExport,
)
from guardian_layer.mlops.triton.storage.publish import ExportPublisher
from guardian_layer.utils.config import TritonExportSettings

REF = ModelRef("short_window", "3", "run-1", "s3://datasets/x.parquet")
PROBA = np.array([[0.7, 0.3], [0.2, 0.8]], dtype=np.float32)
RESULT = TritonExport("short_window", "3", "s3://a/triton", "abc", reused=False)


@dataclass
class Recorder:
    calls: list[str] = field(default_factory=list)


@dataclass
class FakeClassifier:
    def predict_proba(self, features: npt.NDArray[np.float32]) -> npt.NDArray[Any]:
        return PROBA.astype(np.float64)


@dataclass
class FakeSource:
    log: Recorder

    def fetch(self, model_name: str, version: str, workdir: Path) -> SourceModel:
        self.log.calls.append("fetch")
        workdir.mkdir(parents=True)
        path = workdir / "model.ubj"
        path.write_bytes(b"model")
        return SourceModel(
            REF,
            ModelFile(path, "ubj", num_feature=2, num_class=2),
            FakeClassifier(),  # type: ignore[arg-type]
        )


@dataclass
class FakeSampler:
    log: Recorder
    fail: bool = False

    def sample(self, dataset_uri: str, num_feature: int) -> ExportSample:
        self.log.calls.append("sample")
        if self.fail:
            raise OSError("disk full")
        return ExportSample(
            np.zeros((2, 2), dtype=np.float32),
            pl.Series("label", ["a", "b"]),
            ("feat_a", "feat_b"),
        )


@dataclass
class FakeBuilder:
    log: Recorder

    def build(self, source: SourceModel, fmt: object, out: Path) -> Path:
        self.log.calls.append("build")
        out.mkdir(parents=True)
        (out / "config.pbtxt").write_text("x")
        return out


@dataclass
class FakeTriton:
    log: Recorder
    fail_infer: bool = False
    names: list[str] = field(default_factory=list)

    def load(
        self, model_name: str, config_json: str, files: Mapping[str, bytes]
    ) -> None:
        assert files == {"3/model.ubj": b"model"}
        assert json.loads(config_json)["name"] == model_name
        self.names.append(model_name)
        self.log.calls.append("load")

    def wait_ready(self, model_name: str) -> None:
        self.names.append(model_name)
        self.log.calls.append("wait_ready")

    def infer(
        self, model_name: str, features: npt.NDArray[np.float32], max_batch_size: int
    ) -> npt.NDArray[np.float32]:
        self.names.append(model_name)
        self.log.calls.append("infer")
        if self.fail_infer:
            raise TritonUnavailableError("gone")
        return PROBA.copy()

    def unload(self, model_name: str) -> None:
        self.names.append(model_name)
        self.log.calls.append("unload")


@dataclass
class FakeComparer:
    log: Recorder
    fail: bool = False

    def compare(
        self, expected: npt.NDArray[np.float32], actual: npt.NDArray[np.float32]
    ) -> Comparison:
        self.log.calls.append("compare")
        assert expected.dtype == np.float32
        if self.fail:
            raise PredictionMismatchError("row 0")
        return Comparison(2, 0.0, 0)


@dataclass
class FakeExpected:
    log: Recorder

    def write(
        self, sample: ExportSample, probabilities: npt.NDArray[np.float32], path: Path
    ) -> None:
        self.log.calls.append("expected")
        path.parent.mkdir(parents=True)
        path.write_bytes(b"parquet")


@dataclass
class FakePublisher:
    log: Recorder
    stored_result: TritonExport | None = None
    failed: list[Exception] = field(default_factory=list)

    def stored(self, model_name: str, version: str) -> TritonExport | None:
        self.log.calls.append("stored")
        return self.stored_result

    def publish(
        self, ref: ModelRef, staging: Path, sha256: str, atol: float
    ) -> TritonExport:
        self.log.calls.append("publish")
        assert sorted(p.name for p in staging.iterdir()) == ["expected", "repository"]
        return RESULT

    def mark_failed(self, model_name: str, version: str, error: Exception) -> None:
        self.log.calls.append("mark_failed")
        self.failed.append(error)


def exporter(
    log: Recorder,
    publisher: object | None = None,
    triton: FakeTriton | None = None,
    comparer: FakeComparer | None = None,
    sampler: FakeSampler | None = None,
) -> TritonExporter:
    return TritonExporter(
        source=FakeSource(log),  # type: ignore[arg-type]
        sampler=sampler or FakeSampler(log),  # type: ignore[arg-type]
        builder=FakeBuilder(log),  # type: ignore[arg-type]
        renderer=ModelConfigRenderer(1024),
        triton=triton or FakeTriton(log),  # type: ignore[arg-type]
        comparer=comparer or FakeComparer(log),  # type: ignore[arg-type]
        expected=FakeExpected(log),  # type: ignore[arg-type]
        publisher=publisher or FakePublisher(log),  # type: ignore[arg-type]
        max_batch_size=1024,
        atol=1e-5,
    )


def test_happy_path_order() -> None:
    log = Recorder()
    assert exporter(log).export("short_window", "3") == RESULT
    assert log.calls == [
        "stored",
        "fetch",
        "sample",
        "build",
        "load",
        "wait_ready",
        "infer",
        "unload",
        "compare",
        "expected",
        "publish",
    ]


def test_validated_version_is_noop() -> None:
    log = Recorder()
    stored = TritonExport("short_window", "3", "s3://a/triton", "abc", reused=True)
    publisher = FakePublisher(log, stored_result=stored)
    assert exporter(log, publisher=publisher).export("short_window", "3") is stored
    assert log.calls == ["stored"]


def test_mismatch_marks_failed_and_reraises() -> None:
    log = Recorder()
    publisher = FakePublisher(log)
    with pytest.raises(PredictionMismatchError):
        exporter(
            log, publisher=publisher, comparer=FakeComparer(log, fail=True)
        ).export("short_window", "3")
    assert "publish" not in log.calls
    assert isinstance(publisher.failed[0], PredictionMismatchError)


def test_unload_runs_on_infer_failure() -> None:
    log = Recorder()
    with pytest.raises(TritonUnavailableError):
        exporter(log, triton=FakeTriton(log, fail_infer=True)).export(
            "short_window", "3"
        )
    assert log.calls[-2:] == ["unload", "mark_failed"]


def test_build_exporter_wires_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # MlflowClient() without a tracking URI creates mlflow.db in the working folder
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path.as_posix()}/m.db")
    settings = TritonExportSettings(
        max_batch_size=8, validation_url="http://triton.test:8000"
    )
    built = build_exporter(settings, {})
    assert built.renderer.max_batch_size == 8
    assert built.max_batch_size == 8
    assert str(built.triton.http.base_url) == "http://triton.test:8000"


def test_unexpected_error_marks_failed_and_reraises() -> None:
    log = Recorder()
    publisher = FakePublisher(log)
    with pytest.raises(OSError, match="disk full"):
        exporter(log, publisher=publisher, sampler=FakeSampler(log, fail=True)).export(
            "short_window", "3"
        )
    assert isinstance(publisher.failed[0], OSError)


def test_validation_name_is_unique_per_export() -> None:
    log = Recorder()
    first, second = FakeTriton(log), FakeTriton(log)
    exporter(log, triton=first).export("short_window", "3")
    exporter(log, triton=second).export("short_window", "3")
    assert len(set(first.names)) == 1  # load, ready, infer and unload share it
    assert first.names[0].startswith("short_window")
    assert first.names[0] != second.names[0]


@dataclass
class FailingTagClient:
    """An MLflow client whose tag writes fail."""

    def get_model_version(self, name: str, version: str) -> object:
        return type("Version", (), {"tags": {}, "run_id": "run-1"})()

    def set_model_version_tag(self, *args: object) -> None:
        raise MlflowException("server gone")


def test_failed_tagging_keeps_the_original_error() -> None:
    log = Recorder()
    publisher = ExportPublisher(
        FailingTagClient(),  # type: ignore[arg-type]
        "triton",
        "triton_export",
        "triton_export_sha256",
        "triton_export_atol",
        "triton_export_error",
    )
    with pytest.raises(PredictionMismatchError):
        exporter(
            log, publisher=publisher, comparer=FakeComparer(log, fail=True)
        ).export("short_window", "3")


def test_main_logs_in_to_mlflow_before_exporting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from guardian_layer.mlops.triton import export

    calls: list[object] = []

    def fake_login(root: Path) -> None:
        calls.append("login")

    monkeypatch.setattr(export, "configure_mlflow_authentication", fake_login)

    def fake_export(model_name: str, version: str) -> TritonExport:
        calls.append(("export", model_name, version))
        return RESULT

    monkeypatch.setattr(export, "export_to_triton", fake_export)
    assert export.main(["short_window", "3"]) == 0
    assert calls == ["login", ("export", "short_window", "3")]


def test_missing_bucket_settings_raise_missing_dataset_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from guardian_layer.mlops.triton import export

    def no_settings(root: Path) -> None:
        raise ValueError("Set SUPABASE_S3_ENDPOINT or MLFLOW_S3_ENDPOINT_URL")

    monkeypatch.setattr(export, "load_s3_settings", no_settings)
    with pytest.raises(MissingDatasetError, match="MLFLOW_S3_ENDPOINT_URL"):
        export.export_to_triton("short_window", "3")
