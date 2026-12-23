"""Dataset-build orchestration helper (#146)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from guardian_layer.ai.dataset_builder.errors import (
    EmptySplitError,
    InsufficientDataError,
)
from guardian_layer.mlops.orchestration import build as build_mod
from guardian_layer.storage.models import Base, DatasetBuildArtifact


class _SourceStub:
    """Stands in for labeler_source: records what was built and asked for."""

    def __init__(self) -> None:
        self.built: list[object] = []
        self.asked: list[str] = []
        self.labeler = object()

    def __call__(self, settings: object) -> _SourceStub:
        self.built.append(settings)
        return self

    def labeler_for(self, model_name: str) -> object:
        self.asked.append(model_name)
        return self.labeler


def _stub_io(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
    *,
    engine: object | None = None,
    exists: bool = False,
) -> _SourceStub:
    monkeypatch.setattr(build_mod, "find_project_root", lambda *_: tmp_path)
    monkeypatch.setattr(build_mod, "airflow_context", lambda: ("dag", "run"))
    monkeypatch.setattr(build_mod, "make_engine", lambda: engine or object())
    monkeypatch.setattr(build_mod, "create_s3_client", lambda *_: object())
    monkeypatch.setattr(build_mod, "load_s3_settings", lambda *_: object())
    monkeypatch.setattr(
        build_mod,
        "get_settings",
        lambda: SimpleNamespace(dataset_builder=SimpleNamespace(bucket="datasets")),
    )
    monkeypatch.setattr(build_mod, "S3Uploader", lambda *a, **k: object())
    monkeypatch.setattr(
        build_mod,
        "S3ObjectVerifier",
        lambda *a, **k: SimpleNamespace(exists=lambda *, path: exists),
    )
    monkeypatch.setattr(build_mod, "configure_mlflow_authentication", lambda root: None)
    source = _SourceStub()
    monkeypatch.setattr(build_mod, "labeler_source", source)
    return source


def test_run_dataset_build_success(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _stub_io(monkeypatch, tmp_path)
    monkeypatch.setattr(build_mod, "find_existing_artifact", lambda *a, **k: None)

    result_obj = SimpleNamespace(
        uri="s3://datasets/short/abc.parquet",
        content_hash="abcd" * 16,
        artifact_id=7,
        row_count=10,
        time_end=datetime(2026, 3, 1, tzinfo=UTC),
    )
    monkeypatch.setattr(build_mod, "build_dataset", lambda *a, **k: result_obj)

    out = build_mod.run_dataset_build(
        horizon="short",
        model_name="short_window",
        end_time=datetime(2026, 3, 1, tzinfo=UTC),
        root=tmp_path,
    )
    assert out["ok"] is True
    assert out["reused"] is False
    assert out["uri"] == result_obj.uri
    assert out["model_name"] == "short_window"


def test_run_dataset_build_passes_the_production_labeler(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    source = _stub_io(monkeypatch, tmp_path)
    monkeypatch.setattr(build_mod, "find_existing_artifact", lambda *a, **k: None)
    calls: list[dict[str, object]] = []
    result = SimpleNamespace(
        uri="s3://datasets/short/abc.parquet",
        content_hash="abcd" * 16,
        artifact_id=7,
        row_count=10,
        time_end=datetime(2026, 3, 1, tzinfo=UTC),
    )
    monkeypatch.setattr(
        build_mod, "build_dataset", lambda *a, **k: calls.append(k) or result
    )
    build_mod.run_dataset_build(
        horizon="short",
        model_name="short_window",
        end_time=datetime(2026, 3, 1, tzinfo=UTC),
        root=tmp_path,
    )
    assert calls[0]["labeler"] is source.labeler
    assert source.asked == ["short_window"]


def test_run_dataset_build_logs_in_before_asking_mlflow(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    source = _stub_io(monkeypatch, tmp_path)
    monkeypatch.setattr(build_mod, "find_existing_artifact", lambda *a, **k: None)
    monkeypatch.setattr(
        build_mod,
        "configure_mlflow_authentication",
        lambda root: source.asked.append(f"login {root}"),
    )
    error = InsufficientDataError(
        horizon="long", required=timedelta(days=7), available=timedelta(days=1)
    )
    monkeypatch.setattr(build_mod, "build_dataset", Mock(side_effect=error))
    monkeypatch.setattr(build_mod, "alert_insufficient_data", lambda **k: None)
    build_mod.run_dataset_build(
        horizon="long",
        model_name="long_window_24h",
        end_time=datetime(2026, 3, 1, tzinfo=UTC),
        root=tmp_path,
    )
    assert source.asked == [f"login {tmp_path}", "long_window_24h"]


def test_rerun_same_logical_day_reuses_committed_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add(
            DatasetBuildArtifact(
                uri="s3://datasets/short/abc_20260302T015940Z.parquet",
                content_hash="abcd" * 16,
                horizon="short",
                feature_schema=["mean"],
                label_model="short_window",
                label_model_version="short_window",
                row_counts_split={"train": 70, "val": 15, "test": 15},
                row_counts_class={"normal": 100},
                time_start=datetime(2026, 3, 1, 2, 0, tzinfo=UTC),
                time_end=datetime(2026, 3, 2, 1, 59, 40, tzinfo=UTC),
            )
        )
        session.commit()

    source = _stub_io(monkeypatch, tmp_path, engine=engine, exists=True)
    build_calls: list[object] = []
    monkeypatch.setattr(
        build_mod, "build_dataset", lambda *a, **k: build_calls.append((a, k))
    )

    out = build_mod.run_dataset_build(
        horizon="short",
        model_name="short_window",
        start_time=datetime(2026, 3, 1, 2, 0, tzinfo=UTC),
        end_time=datetime(2026, 3, 2, 2, 0, tzinfo=UTC),
        root=tmp_path,
    )
    assert build_calls == []
    assert source.built == []  # a rerun of a built day never contacts MLflow
    assert out["ok"] is True
    assert out["reused"] is True
    assert out["uri"] == "s3://datasets/short/abc_20260302T015940Z.parquet"
    assert out["row_count"] == 100


@pytest.mark.parametrize(
    "error",
    [
        InsufficientDataError(
            horizon="short", required=timedelta(hours=4), available=timedelta(0)
        ),
        EmptySplitError(horizon="long", missing=["val"], timestamps=2),
    ],
)
def test_insufficient_data_returns_ok_false_and_alerts(
    monkeypatch: pytest.MonkeyPatch, tmp_path, error: ValueError
) -> None:
    alerts: list[dict[str, object]] = []
    _stub_io(monkeypatch, tmp_path)
    monkeypatch.setattr(build_mod, "find_existing_artifact", lambda *a, **k: None)

    def boom(*_a, **_k):
        raise error

    monkeypatch.setattr(build_mod, "build_dataset", boom)
    monkeypatch.setattr(
        build_mod,
        "alert_insufficient_data",
        lambda **kwargs: alerts.append(kwargs),
    )

    out = build_mod.run_dataset_build(
        horizon="short",
        model_name="short_window",
        end_time=datetime(2026, 3, 1, tzinfo=UTC),
        root=tmp_path,
    )
    assert out["ok"] is False
    assert out["reason"] == "insufficient_data"
    assert len(alerts) == 1
    assert alerts[0]["model_name"] == "short_window"


@pytest.mark.parametrize(
    "alert_error",
    [
        FileNotFoundError("missing secrets/smtp_password.txt"),
        ValueError("empty secret file"),
    ],
)
def test_insufficient_data_still_skips_when_smtp_secrets_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path, alert_error: Exception
) -> None:
    _stub_io(monkeypatch, tmp_path)
    monkeypatch.setattr(build_mod, "find_existing_artifact", lambda *a, **k: None)

    def boom(*_a, **_k):
        raise InsufficientDataError(
            horizon="short",
            required=timedelta(hours=4),
            available=timedelta(0),
        )

    monkeypatch.setattr(build_mod, "build_dataset", boom)

    def fail_alert(**_kwargs: object) -> None:
        raise alert_error

    monkeypatch.setattr(build_mod, "alert_insufficient_data", fail_alert)

    out = build_mod.run_dataset_build(
        horizon="short",
        model_name="short_window",
        end_time=datetime(2026, 3, 1, tzinfo=UTC),
        root=tmp_path,
    )
    assert out["ok"] is False
    assert out["reason"] == "insufficient_data"


def test_insufficient_data_still_skips_when_alert_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    from guardian_layer.mlops.gate.exceptions import NotificationError

    _stub_io(monkeypatch, tmp_path)
    monkeypatch.setattr(build_mod, "find_existing_artifact", lambda *a, **k: None)

    def boom(*_a, **_k):
        raise InsufficientDataError(
            horizon="short",
            required=timedelta(hours=4),
            available=timedelta(0),
        )

    monkeypatch.setattr(build_mod, "build_dataset", boom)

    def fail_alert(**_kwargs: object) -> None:
        raise NotificationError("smtp down")

    monkeypatch.setattr(build_mod, "alert_insufficient_data", fail_alert)

    out = build_mod.run_dataset_build(
        horizon="short",
        model_name="short_window",
        end_time=datetime(2026, 3, 1, tzinfo=UTC),
        root=tmp_path,
    )
    assert out["ok"] is False
    assert out["reason"] == "insufficient_data"
