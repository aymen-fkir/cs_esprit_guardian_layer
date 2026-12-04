from __future__ import annotations

import os
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
from xgboost import XGBClassifier

import mlflow
from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.mlops import training_tracking
from guardian_layer.models import Anomalies, ApprovalStatus
from guardian_layer.utils.config import get_settings


def _make_candidate(run_dir) -> None:
    for artifact in training_tracking.REQUIRED_ARTIFACTS:
        path = run_dir / artifact
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"artifact")


def _make_model() -> BaselineModel:
    return BaselineModel(
        classifier=XGBClassifier(),
        method="fft",
        threshold=0.5,
        keys=(),
        classes=(Anomalies.SENSOR_MALFUNCTION, Anomalies.NOT_SENSOR_DATA),
    )


def test_publish_logs_required_run_data_and_unchecked_model(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "short" / "candidate"
    run_dir.mkdir(parents=True)
    _make_candidate(run_dir)
    logged: dict[str, Any] = {"metrics": {}, "params": {}, "tags": {}}
    version_tags: dict[str, str] = {}
    xgboost_calls: list[tuple[object, str]] = []
    artifact_calls: list[tuple[str, str]] = []
    experiment_names: list[str] = []

    @contextmanager
    def start_run(run_name: str):
        assert run_name == "short-candidate"
        yield SimpleNamespace(info=SimpleNamespace(run_id="run-123"))

    class FakeClient:
        def get_run(self, run_id: str):
            assert run_id == "run-123"
            return SimpleNamespace(
                data=SimpleNamespace(
                    metrics=logged["metrics"],
                    params=logged["params"],
                    tags=logged["tags"],
                )
            )

        def list_artifacts(self, run_id: str, path: str | None = None):
            assert run_id == "run-123"
            if path is None:
                return [SimpleNamespace(path="training", is_dir=True)]
            if path == "training":
                return [
                    SimpleNamespace(
                        path=f"training/{artifact}",
                        is_dir=artifact == "model",
                    )
                    for artifact in (
                        "confusion_matrix.png",
                        "roc_curve_ovr.png",
                        "pr_curve_ovr.png",
                        "metrics.json",
                        "model",
                    )
                ]
            if path == "training/model":
                return [
                    SimpleNamespace(path=f"training/model/{filename}", is_dir=False)
                    for filename in ("model.json", "meta.json")
                ]
            raise AssertionError(f"Unexpected artifact listing path: {path}")

        def set_model_version_tag(
            self, model_name: str, version: str, key: str, value: str
        ) -> None:
            assert (model_name, version) == ("short_window", "7")
            version_tags[key] = value

        def get_model_version(self, model_name: str, version: str):
            assert (model_name, version) == ("short_window", "7")
            return SimpleNamespace(tags=version_tags)

    monkeypatch.setenv("GIT_COMMIT", "abc123")
    monkeypatch.setenv("AIRFLOW_CTX_DAG_ID", "train_short")
    monkeypatch.setenv("AIRFLOW_CTX_DAG_RUN_ID", "scheduled__2025-01-01")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "airflow")
    monkeypatch.setenv("MLFLOW_TRACKING_PASSWORD", "test-password")
    monkeypatch.setattr(mlflow, "set_experiment", experiment_names.append)
    monkeypatch.setattr(mlflow, "start_run", start_run)
    monkeypatch.setattr(
        mlflow, "log_params", lambda params: logged["params"].update(params)
    )
    monkeypatch.setattr(mlflow, "set_tags", lambda tags: logged["tags"].update(tags))
    monkeypatch.setattr(
        mlflow, "log_metrics", lambda metrics: logged["metrics"].update(metrics)
    )
    monkeypatch.setattr(
        mlflow,
        "log_artifacts",
        lambda path, artifact_path: artifact_calls.append((path, artifact_path)),
    )

    def log_xgboost_model(model, name):
        xgboost_calls.append((model, name))
        return SimpleNamespace(model_uri="runs:/run-123/model")

    monkeypatch.setattr(training_tracking, "log_xgboost_model", log_xgboost_model)
    monkeypatch.setattr(
        mlflow, "register_model", lambda uri, name: SimpleNamespace(version="7")
    )
    monkeypatch.setattr(training_tracking, "MlflowClient", FakeClient)

    metrics = {name: 0.5 for name in training_tracking.REQUIRED_METRICS}
    metrics["model_size_mb"] = 0.25
    candidate_model = _make_model()
    result = training_tracking.publish_training_run(
        root=tmp_path,
        horizon="short",
        model=candidate_model,
        run_dir=run_dir,
        dataset_uri="s3://datasets/short/candidate.parquet",
        dataset_hash="dataset-sha256",
        split_sizes={"train": 10, "val": 5, "test": 5},
        hyperparameters={"max_depth": 4, "random_state": 0},
        metrics=metrics,
    )

    assert result.run_id == "run-123"
    assert result.experiment_name == (
        f"{get_settings().mlflow.training_experiment_prefix}-short"
    )
    assert experiment_names == [result.experiment_name]
    assert result.model_name == "short_window"
    assert result.model_version == "7"
    assert xgboost_calls == [(candidate_model.classifier, "xgboost_model")]
    assert artifact_calls == [(str(run_dir), "training")]
    assert logged["metrics"] == metrics
    assert logged["params"]["split_train_rows"] == 10
    assert logged["params"]["hyperparameter_max_depth"] == 4
    assert logged["tags"] == {
        "git_commit": "abc123",
        "dataset_uri": "s3://datasets/short/candidate.parquet",
        "dataset_hash": "dataset-sha256",
        "airflow_dag_id": "train_short",
        "airflow_run_id": "scheduled__2025-01-01",
    }
    assert version_tags == {
        get_settings().mlflow.approval_tag: ApprovalStatus.UNCHECKED.value
    }


def test_publish_rejects_missing_candidate_artifact_before_logging(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = tmp_path / "candidate"
    run_dir.mkdir()
    _make_candidate(run_dir)
    (run_dir / "roc_curve_ovr.png").unlink()
    mlflow_calls: list[str] = []
    monkeypatch.setattr(
        mlflow,
        "set_experiment",
        lambda name: mlflow_calls.append("set_experiment"),
    )

    with pytest.raises(FileNotFoundError, match="roc_curve_ovr.png"):
        training_tracking.publish_training_run(
            root=tmp_path,
            horizon="short",
            model=_make_model(),
            run_dir=run_dir,
            dataset_uri="local://candidate.parquet",
            dataset_hash="dataset-sha256",
            split_sizes={"train": 10, "val": 5, "test": 5},
            hyperparameters={"random_state": 0},
            metrics={name: 0.5 for name in training_tracking.REQUIRED_METRICS},
        )

    assert mlflow_calls == []


def test_authentication_reads_airflow_secret_file_when_password_is_not_in_environment(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secrets_dir = tmp_path / "secrets"
    secrets_dir.mkdir()
    (secrets_dir / "mlflow_airflow_password.txt").write_text(
        "local-test-secret", encoding="utf-8"
    )
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test")
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)

    training_tracking.configure_mlflow_authentication(tmp_path)

    assert os.environ["MLFLOW_TRACKING_USERNAME"] == "airflow"
    assert os.environ["MLFLOW_TRACKING_PASSWORD"] == "local-test-secret"


def test_authentication_rejects_non_airflow_account(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test")
    monkeypatch.setenv("MLFLOW_TRACKING_USERNAME", "training_writer")

    with pytest.raises(ValueError, match="authenticate as the MLflow 'airflow' user"):
        training_tracking.configure_mlflow_authentication(tmp_path)
