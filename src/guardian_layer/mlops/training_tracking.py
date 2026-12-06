"""Backward-compatible facade for training-run publication."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path, PurePosixPath

from mlflow.tracking import MlflowClient
from mlflow.xgboost import log_model as log_xgboost_model

import mlflow
from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.horizons import HORIZONS
from guardian_layer.mlops.provenance import airflow_context, git_commit
from guardian_layer.mlops.publishing.validation import (
    REQUIRED_ARTIFACTS,
    REQUIRED_METRICS,
    SPLIT_NAMES,
    validate_inputs,
)
from guardian_layer.mlops.schema import TrainingPublication
from guardian_layer.models import ApprovalStatus
from guardian_layer.utils.config import get_settings

HORIZON_MODEL_NAMES = {name: horizon.model_name for name, horizon in HORIZONS.items()}


def _build_parameters(
    horizon: str,
    split_sizes: Mapping[str, int],
    hyperparameters: Mapping[str, str | int | float | bool],
) -> dict[str, str | int | float | bool]:
    return {
        "horizon": horizon,
        **{f"split_{name}_rows": split_sizes[name] for name in SPLIT_NAMES},
        **{f"hyperparameter_{name}": value for name, value in hyperparameters.items()},
    }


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


def _verify_run(
    client: MlflowClient,
    run_id: str,
    parameters: Mapping[str, str | int | float | bool],
    tags: Mapping[str, str],
    metrics: Mapping[str, float],
) -> None:
    run = client.get_run(run_id)
    missing_metrics = sorted(REQUIRED_METRICS - run.data.metrics.keys())
    missing_params = sorted(parameters.keys() - run.data.params.keys())
    missing_tags = sorted(
        name for name, value in tags.items() if run.data.tags.get(name) != value
    )
    required_artifact_paths = {
        (PurePosixPath("training") / artifact).as_posix()
        for artifact in REQUIRED_ARTIFACTS
    }
    missing_artifacts = sorted(
        required_artifact_paths - _logged_artifact_paths(client, run_id)
    )
    if missing_metrics or missing_params or missing_tags or missing_artifacts:
        raise RuntimeError(
            "MLflow run is missing required data: "
            f"metrics={missing_metrics}, params={missing_params}, "
            f"tags={missing_tags}, artifacts={missing_artifacts}"
        )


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
    validate_inputs(run_dir, metrics, split_sizes)
    if horizon not in HORIZON_MODEL_NAMES:
        raise ValueError(f"Unsupported model-training horizon: {horizon!r}")

    settings = get_settings().mlflow
    experiment_name = f"{settings.training_experiment_prefix}-{horizon}"
    model_name = HORIZON_MODEL_NAMES[horizon]
    parameters = _build_parameters(horizon, split_sizes, hyperparameters)
    dag_id, dag_run_id = airflow_context()
    tags = {
        "git_commit": git_commit(root),
        settings.dataset_uri_tag: dataset_uri,
        settings.dataset_hash_tag: dataset_hash,
        "airflow_dag_id": dag_id,
        "airflow_run_id": dag_run_id,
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
        model_info = log_xgboost_model(model.classifier, name="xgboost_model")
        run_id = active_run.info.run_id
        _verify_run(client, run_id, parameters, tags, metrics)

    if run_id is None:
        raise RuntimeError("MLflow did not return an ID for the training run.")
    if model_info is None:
        raise RuntimeError("MLflow did not return a logged XGBoost model.")
    if not model_info.model_uri:
        raise RuntimeError("MLflow did not return a URI for the logged XGBoost model.")

    try:
        registered = mlflow.register_model(
            model_info.model_uri,
            model_name,
            tags={settings.approval_tag: ApprovalStatus.UNCHECKED.value},
        )
    except TypeError:
        registered = mlflow.register_model(model_info.model_uri, model_name)
        client.set_model_version_tag(
            model_name,
            str(registered.version),
            settings.approval_tag,
            ApprovalStatus.UNCHECKED.value,
        )
    version = str(registered.version)
    registered_version = client.get_model_version(model_name, version)
    if (
        registered_version.tags.get(settings.approval_tag)
        != ApprovalStatus.UNCHECKED.value
    ):
        raise RuntimeError(
            f"Registered model {model_name} version {version} is not tagged unchecked."
        )
    return TrainingPublication(
        run_id=run_id,
        experiment_name=experiment_name,
        model_name=model_name,
        model_version=version,
    )
