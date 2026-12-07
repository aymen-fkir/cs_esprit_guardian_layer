"""Train-and-publish orchestration helper (#146)."""

from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace

import pytest

from guardian_layer.mlops.orchestration import train as train_mod


def _stub_training_runner(monkeypatch: pytest.MonkeyPatch, impl) -> None:
    """Avoid importing nbformat (training-image-only) in unit tests."""
    nbformat = ModuleType("nbformat")
    nbclient = ModuleType("nbclient")
    nbclient.NotebookClient = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "nbformat", nbformat)
    monkeypatch.setitem(sys.modules, "nbclient", nbclient)
    import guardian_layer.mlops.run_training_notebook as runner

    monkeypatch.setattr(runner, "execute_training_notebook", impl)


def test_skips_when_already_published(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(train_mod, "find_project_root", lambda *_: tmp_path)
    monkeypatch.setattr(train_mod, "airflow_context", lambda: ("dag", "run"))
    monkeypatch.setattr(
        train_mod,
        "find_published_version",
        lambda **_: ("run-1", "3"),
    )
    called: list[str] = []
    _stub_training_runner(monkeypatch, lambda *_: called.append("train"))
    out = train_mod.run_train_and_publish(
        horizon="short",
        model_name="short_window",
        dataset_uri="s3://datasets/short/x.parquet",
        root=tmp_path,
    )
    assert out["skipped"] is True
    assert out["model_version"] == "3"
    assert called == []


def test_trains_and_passes_s3_dataset_uri_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(train_mod, "find_project_root", lambda *_: tmp_path)
    monkeypatch.setattr(train_mod, "airflow_context", lambda: ("dag", "run"))
    lookups = [None, ("run-9", "2")]

    def fake_lookup(**_kwargs):
        return lookups.pop(0)

    monkeypatch.setattr(train_mod, "find_published_version", fake_lookup)
    local_file = tmp_path / "data.parquet"
    monkeypatch.setattr(
        train_mod,
        "download_dataset_uri",
        lambda *_a, **_k: SimpleNamespace(path=local_file),
    )

    seen_env: dict[str, str | None] = {}

    def fake_train(horizon: str) -> None:
        seen_env["dataset"] = os.environ.get("GUARDIAN_TRAINING_DATASET")
        seen_env["dataset_uri"] = os.environ.get("GUARDIAN_TRAINING_DATASET_URI")
        seen_env["git_commit"] = os.environ.get("GIT_COMMIT")

    _stub_training_runner(monkeypatch, fake_train)
    out = train_mod.run_train_and_publish(
        horizon="short",
        model_name="short_window",
        dataset_uri="s3://datasets/short/x.parquet",
        git_commit="abc",
        root=tmp_path,
    )
    assert out["skipped"] is False
    assert out["model_version"] == "2"
    assert seen_env == {
        "dataset": str(local_file),
        "dataset_uri": "s3://datasets/short/x.parquet",
        "git_commit": "abc",
    }
    assert "GUARDIAN_TRAINING_DATASET_URI" not in os.environ
