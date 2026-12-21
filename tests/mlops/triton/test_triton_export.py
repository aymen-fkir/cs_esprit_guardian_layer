"""export_to_triton: MLflow login, settings, plain-data result, no CLI (#144)."""

import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from guardian_layer.mlops.triton import export
from guardian_layer.mlops.triton.exceptions import MissingDatasetError
from guardian_layer.mlops.triton.schema import TritonExport
from guardian_layer.utils.config import TritonExportSettings

RESULT = TritonExport("short_window", "3", "s3://a/triton", "abc", reused=False)


def test_export_to_triton_logs_in_then_exports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []
    monkeypatch.setattr(
        export, "configure_mlflow_authentication", lambda root: calls.append("login")
    )
    monkeypatch.setattr(export, "load_s3_settings", lambda root: object())
    monkeypatch.setattr(export, "storage_options", lambda s3: {})
    monkeypatch.setattr(export, "MlflowClient", lambda: object())
    monkeypatch.setattr(export, "build_dependencies", lambda *args: "deps")

    @contextmanager
    def fake_client(*args: object) -> Iterator[str]:
        calls.append("open")
        yield "triton"
        calls.append("close")

    class FakeExporter:
        def export(self, model_name: str, version: str) -> TritonExport:
            calls.append(("export", model_name, version))
            return RESULT

    def fake_create(factory: object, name: str) -> FakeExporter:
        calls.append(("create", name))
        return FakeExporter()

    monkeypatch.setattr(export, "triton_client", fake_client)
    monkeypatch.setattr(export.ExporterFactory, "create", fake_create)
    assert export.export_to_triton("short_window", "3") == RESULT
    assert calls == [
        "login",
        "open",
        ("create", "fil"),
        ("export", "short_window", "3"),
        "close",
    ]


def test_export_task_payload_is_plain_data() -> None:
    payload = export.export_payload(RESULT)
    assert pickle.loads(pickle.dumps(payload)) == payload
    assert all(isinstance(value, (str, bool)) for value in payload.values())
    assert payload["artifact_uri"] == "s3://a/triton"


def test_no_cli() -> None:
    assert not hasattr(export, "main")


def test_missing_bucket_settings_raise_missing_dataset_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_settings(root: Path) -> None:
        raise ValueError("Set SUPABASE_S3_ENDPOINT or MLFLOW_S3_ENDPOINT_URL")

    monkeypatch.setattr(export, "configure_mlflow_authentication", lambda root: None)
    monkeypatch.setattr(export, "load_s3_settings", no_settings)
    with pytest.raises(MissingDatasetError, match="MLFLOW_S3_ENDPOINT_URL"):
        export.export_to_triton("short_window", "3")


def test_build_dependencies_wires_settings() -> None:
    settings = TritonExportSettings(max_batch_size=8, atol=1e-3)
    triton = object()
    deps = export.build_dependencies(settings, "meta.json", {}, triton, object())  # type: ignore[arg-type]
    assert deps.renderer.max_batch_size == 8
    assert deps.max_batch_size == 8
    assert deps.atol == 1e-3
    assert deps.triton is triton
    # #194: the export downloads and copies the run's meta.json under this name
    assert deps.source.meta_file == "meta.json"  # type: ignore[attr-defined]
    assert deps.builder.meta_file == "meta.json"
