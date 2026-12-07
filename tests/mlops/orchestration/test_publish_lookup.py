"""Publish idempotency lookup (#146)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from guardian_layer.mlops.orchestration import publish_lookup as lookup


class FakeClient:
    def __init__(
        self,
        versions: list[SimpleNamespace],
        runs: dict[str, SimpleNamespace],
    ) -> None:
        self._versions = versions
        self._runs = runs

    def search_model_versions(self, filter_string: str):
        return self._versions

    def get_run(self, run_id: str):
        return self._runs[run_id]


def test_find_published_version_match(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(lookup, "find_project_root", lambda *_: tmp_path)
    monkeypatch.setattr(lookup, "configure_mlflow_authentication", lambda *_: None)
    versions = [SimpleNamespace(run_id="r1", version="4")]
    runs = {
        "r1": SimpleNamespace(
            data=SimpleNamespace(
                tags={
                    "airflow_dag_id": "train_short_models",
                    "airflow_run_id": "scheduled__1",
                }
            )
        )
    }
    monkeypatch.setattr(lookup, "MlflowClient", lambda: FakeClient(versions, runs))
    found = lookup.find_published_version(
        model_name="short_window",
        dag_id="train_short_models",
        run_id="scheduled__1",
        root=tmp_path,
    )
    assert found == ("r1", "4")


def test_find_published_version_matches_rerun_on_same_dataset_and_commit(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.setattr(lookup, "find_project_root", lambda *_: tmp_path)
    monkeypatch.setattr(lookup, "configure_mlflow_authentication", lambda *_: None)
    versions = [SimpleNamespace(run_id="r1", version="4")]
    runs = {
        "r1": SimpleNamespace(
            data=SimpleNamespace(
                tags={
                    "airflow_dag_id": "train_short_models",
                    "airflow_run_id": "scheduled__2026-03-01",
                    "dataset_uri": "s3://datasets/short/abc.parquet",
                    "git_commit": "deadbeef",
                }
            )
        )
    }
    monkeypatch.setattr(lookup, "MlflowClient", lambda: FakeClient(versions, runs))
    # New manual rerun of the same logical day (different run_id) reuses version 4
    found = lookup.find_published_version(
        model_name="short_window",
        dag_id="train_short_models",
        run_id="manual__rerun",
        dataset_uri="s3://datasets/short/abc.parquet",
        git_commit="deadbeef",
        root=tmp_path,
    )
    assert found == ("r1", "4")
    # Different git commit is NOT treated as a duplicate
    assert (
        lookup.find_published_version(
            model_name="short_window",
            dag_id="train_short_models",
            run_id="manual__rerun",
            dataset_uri="s3://datasets/short/abc.parquet",
            git_commit="cafebabe",
            root=tmp_path,
        )
        is None
    )


def test_find_published_version_miss(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(lookup, "find_project_root", lambda *_: tmp_path)
    monkeypatch.setattr(lookup, "configure_mlflow_authentication", lambda *_: None)
    monkeypatch.setattr(lookup, "MlflowClient", lambda: FakeClient([], {}))
    assert (
        lookup.find_published_version(
            model_name="short_window",
            dag_id="train_short_models",
            run_id="other",
            root=tmp_path,
        )
        is None
    )
