"""ExportPublisher: artifacts first, tags last; failed tag never masks (#144)."""

from dataclasses import dataclass, field
from pathlib import Path

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from guardian_layer.mlops.triton.exceptions import (
    MissingRunError,
    ModelVersionNotFoundError,
    PredictionMismatchError,
)
from guardian_layer.mlops.triton.schema import ModelRef
from guardian_layer.mlops.triton.storage.publish import ExportPublisher

REF = ModelRef("short_window", "3", "run-1", "s3://datasets/x.parquet")


@dataclass
class FakeVersion:
    tags: dict[str, str]
    run_id: str | None = "run-1"
    name: str = "short_window"
    version: str = "3"


@dataclass
class FakeRunInfo:
    artifact_uri: str = "s3://mlflow-artifacts/1/run-1/artifacts"


@dataclass
class FakeRun:
    info: FakeRunInfo = field(default_factory=FakeRunInfo)


@dataclass
class FakeClient:
    tags: dict[str, str] = field(default_factory=dict)
    calls: list[tuple[str, ...]] = field(default_factory=list)
    fail_upload: bool = False
    fail_tags: bool = False
    missing: bool = False
    run_id: str | None = "run-1"
    artifact_uri: object = "s3://mlflow-artifacts/1/run-1/artifacts"

    def log_artifacts(self, run_id: str, local_dir: str, artifact_path: str) -> None:
        if self.fail_upload:
            raise MlflowException("upload cut short")
        self.calls.append(("log_artifacts", run_id, artifact_path))

    def set_model_version_tag(
        self, name: str, version: str, key: str, value: str
    ) -> None:
        if self.fail_tags:
            raise MlflowException("server gone")
        self.calls.append(("tag", key, value))
        self.tags[key] = value

    def get_model_version(self, name: str, version: str) -> FakeVersion:
        if self.missing:
            raise MlflowException("not found", error_code=RESOURCE_DOES_NOT_EXIST)
        return FakeVersion(tags=dict(self.tags), run_id=self.run_id)

    def get_run(self, run_id: str) -> FakeRun:
        return FakeRun(FakeRunInfo(self.artifact_uri))  # type: ignore[arg-type]


def publisher(client: FakeClient) -> ExportPublisher:
    return ExportPublisher(
        client,  # type: ignore[arg-type]
        "triton",
        "triton_export",
        "triton_export_sha256",
        "triton_export_atol",
        "triton_export_error",
    )


def test_tags_after_upload(tmp_path: Path) -> None:
    client = FakeClient()
    result = publisher(client).publish(REF, tmp_path, "abc", 1e-5)
    assert client.calls[0] == ("log_artifacts", "run-1", "triton")
    assert client.calls[-1] == ("tag", "triton_export", "validated")
    assert ("tag", "triton_export_sha256", "abc") in client.calls
    assert ("tag", "triton_export_atol", "1e-05") in client.calls
    assert result.sha256 == "abc"
    assert result.artifact_uri == "s3://mlflow-artifacts/1/run-1/artifacts/triton"
    assert result.reused is False


def test_upload_failure_sets_no_validated_tag(tmp_path: Path) -> None:
    client = FakeClient(fail_upload=True)
    with pytest.raises(MlflowException):
        publisher(client).publish(REF, tmp_path, "abc", 1e-5)
    assert "triton_export" not in client.tags


def test_stored_returns_result_when_validated() -> None:
    client = FakeClient(
        tags={"triton_export": "validated", "triton_export_sha256": "abc"}
    )
    stored = publisher(client).stored("short_window", "3")
    assert stored is not None
    assert stored.reused is True
    assert stored.sha256 == "abc"


@pytest.mark.parametrize("tags", [{}, {"triton_export": "failed"}])
def test_stored_returns_none_when_untagged_or_failed(tags: dict[str, str]) -> None:
    assert publisher(FakeClient(tags=tags)).stored("short_window", "3") is None


def test_mark_failed_sets_status_and_reason() -> None:
    client = FakeClient()
    publisher(client).mark_failed(
        "short_window", "3", PredictionMismatchError("x" * 400)
    )
    assert client.tags["triton_export"] == "failed"
    assert len(client.tags["triton_export_error"]) <= 250
    assert client.tags["triton_export_error"].startswith("PredictionMismatchError")


def test_mark_failed_swallows_mlflow_error() -> None:
    publisher(FakeClient(fail_tags=True)).mark_failed(
        "short_window", "3", PredictionMismatchError("x")
    )


def test_stored_maps_missing_version() -> None:
    with pytest.raises(ModelVersionNotFoundError, match="no version 3"):
        publisher(FakeClient(missing=True)).stored("short_window", "3")


def test_stored_with_none_run_id_raises() -> None:
    client = FakeClient(tags={"triton_export": "validated"}, run_id=None)
    with pytest.raises(MissingRunError, match="short_window"):
        publisher(client).stored("short_window", "3")


def test_stored_with_empty_artifact_uri_raises() -> None:
    client = FakeClient(tags={"triton_export": "validated"}, artifact_uri="")
    with pytest.raises(MissingRunError, match="artifact"):
        publisher(client).stored("short_window", "3")
