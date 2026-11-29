"""Publish a completed model-training run and candidate to MLflow."""

from __future__ import annotations

import math
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from mlflow.tracking import MlflowClient
from mlflow.xgboost import log_model as log_xgboost_model

import mlflow
from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.models import ApprovalStatus
from guardian_layer.utils.config import get_settings

REQUIRED_METRICS = {
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "precision_weighted",
    "recall_weighted",
    "f1_weighted",
    "fpr",
    "roc_auc_ovr_macro",
    "model_size_mb",
}
REQUIRED_ARTIFACTS = {
    "confusion_matrix.png",
    "roc_curve_ovr.png",
    "pr_curve_ovr.png",
    "metrics.json",
    "model/model.json",
    "model/meta.json",
}
HORIZON_MODEL_NAMES = {
    "short": "short_window",
    "long": "long_window_24h",
}
SPLIT_NAMES = ("train", "val", "test")


@dataclass(frozen=True)
class TrainingPublication:
    run_id: str
    experiment_name: str
    model_name: str
    model_version: str


def _git_commit(root: Path) -> str:
    commit = os.environ.get("GIT_COMMIT")
    if commit and commit.strip():
        return commit.strip()
    result = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    commit = result.stdout.strip()
    if not commit:
        raise RuntimeError("Could not determine the source Git commit.")
    return commit


def configure_mlflow_authentication(root: Path) -> None:
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise ValueError("MLFLOW_TRACKING_URI must point to the MLflow server.")

    username = os.environ.get("MLFLOW_TRACKING_USERNAME", "airflow")
    if username != "airflow":
        raise ValueError(
            "Training runs must authenticate as the MLflow 'airflow' user."
        )
    os.environ["MLFLOW_TRACKING_USERNAME"] = username

    if os.environ.get("MLFLOW_TRACKING_PASSWORD"):
        return
    password_file = root / "secrets" / "mlflow_airflow_password.txt"
    if not password_file.is_file():
        raise FileNotFoundError(
            f"MLflow service-account password file is missing: {password_file}"
        )
    password = password_file.read_text(encoding="utf-8-sig").strip()
    if not password:
        raise ValueError(
            f"MLflow service-account password file is empty: {password_file}"
        )
    os.environ["MLFLOW_TRACKING_PASSWORD"] = password


def _validate_inputs(
    run_dir: Path,
    metrics: Mapping[str, float],
    split_sizes: Mapping[str, int],
) -> None:
    missing_metrics = sorted(REQUIRED_METRICS - metrics.keys())
    if missing_metrics:
        raise ValueError(f"Required MLflow metrics are missing: {missing_metrics}")
    invalid_metrics = sorted(
        name for name in REQUIRED_METRICS if not math.isfinite(metrics[name])
    )
    if invalid_metrics:
        raise ValueError(f"Required MLflow metrics are not finite: {invalid_metrics}")
    if set(split_sizes) != set(SPLIT_NAMES) or any(
        size <= 0 for size in split_sizes.values()
    ):
        raise ValueError(
            "MLflow training split sizes must provide non-empty train, val, and test."
        )
    missing_artifacts = sorted(
        artifact
        for artifact in REQUIRED_ARTIFACTS
        if not (run_dir / artifact).is_file()
    )
    if missing_artifacts:
        raise FileNotFoundError(
            f"Required training artifacts are missing: {missing_artifacts}"
        )


def _logged_artifact_paths(client: MlflowClient, run_id: str) -> set[str]:
    paths: set[str] = set()

    def visit(path: str | None = None) -> None:
        for artifact in client.list_artifacts(run_id, path):
            artifact_path = PurePosixPath(artifact.path)
            if artifact.is_dir:
                visit(artifact.path)
            else:
                paths.add(artifact_path.as_posix())

    visit()
    return paths


def publish_training_run(
    *,
    root: Path,
    horizon: str,
    model: BaselineModel,
    run_dir: Path,
    dataset_uri: str,
    dataset_hash: str,
    split_sizes: Mapping[str, int],
    hyperparameters: Mapping[str, str | int | float | bool],
    metrics: Mapping[str, float],
) -> TrainingPublication:
    """Log required run data, XGBoost model, and a pending registry version."""
    if horizon not in HORIZON_MODEL_NAMES:
        raise ValueError(f"Unsupported model-training horizon: {horizon!r}")
    _validate_inputs(run_dir, metrics, split_sizes)

    settings = get_settings().mlflow
    experiment_name = f"{settings.training_experiment_prefix}-{horizon}"
    model_name = HORIZON_MODEL_NAMES[horizon]
    airflow_dag_id = os.environ.get("AIRFLOW_CTX_DAG_ID", "manual")
    airflow_run_id = os.environ.get("AIRFLOW_CTX_DAG_RUN_ID", "manual")
    parameters: dict[str, str | int | float | bool] = {
        "horizon": horizon,
        **{f"split_{name}_rows": split_sizes[name] for name in SPLIT_NAMES},
        **{f"hyperparameter_{name}": value for name, value in hyperparameters.items()},
    }
    tags = {
        "git_commit": _git_commit(root),
        "dataset_uri": dataset_uri,
        "dataset_hash": dataset_hash,
        "airflow_dag_id": airflow_dag_id,
        "airflow_run_id": airflow_run_id,
    }

    configure_mlflow_authentication(root)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()
    model_info = None
    run_id: str | None = None
    with mlflow.start_run(run_name=f"{horizon}-{run_dir.name}") as active_run:
        mlflow.log_params(parameters)
        mlflow.set_tags(tags)
        mlflow.log_metrics(dict(metrics))
        mlflow.log_artifacts(str(run_dir), artifact_path="training")
        model_info = log_xgboost_model(
            model.classifier,
            name="xgboost_model",
        )
        run_id = active_run.info.run_id

    if run_id is None:
        raise RuntimeError("MLflow did not return an ID for the training run.")
    if model_info is None or not model_info.model_uri:
        raise RuntimeError("MLflow did not return a URI for the logged XGBoost model.")
    run = client.get_run(run_id)
    missing_logged_metrics = sorted(REQUIRED_METRICS - run.data.metrics.keys())
    missing_logged_params = sorted(parameters.keys() - run.data.params.keys())
    missing_logged_tags = sorted(
        name for name, value in tags.items() if run.data.tags.get(name) != value
    )
    if missing_logged_metrics or missing_logged_params or missing_logged_tags:
        raise RuntimeError(
            "MLflow run is missing required data: "
            f"metrics={missing_logged_metrics}, "
            f"params={missing_logged_params}, tags={missing_logged_tags}"
        )

    required_artifact_paths = {
        (PurePosixPath("training") / artifact).as_posix()
        for artifact in REQUIRED_ARTIFACTS
    }
    missing_logged_artifacts = sorted(
        required_artifact_paths - _logged_artifact_paths(client, run_id)
    )
    if missing_logged_artifacts:
        raise RuntimeError(
            f"MLflow run is missing required artifacts: {missing_logged_artifacts}"
        )

    registered = mlflow.register_model(model_info.model_uri, model_name)
    version = str(registered.version)
    client.set_model_version_tag(
        model_name,
        version,
        settings.approval_tag,
        ApprovalStatus.PENDING.value,
    )
    registered_version = client.get_model_version(model_name, version)
    if (
        registered_version.tags.get(settings.approval_tag)
        != ApprovalStatus.PENDING.value
    ):
        raise RuntimeError(
            f"Registered model {model_name} version {version} is not pending approval."
        )

    return TrainingPublication(
        run_id=run_id,
        experiment_name=experiment_name,
        model_name=model_name,
        model_version=version,
    )
