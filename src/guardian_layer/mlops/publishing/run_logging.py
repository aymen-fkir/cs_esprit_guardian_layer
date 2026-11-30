"""MLflow run logging."""

from __future__ import annotations

from pathlib import Path

from mlflow.xgboost import log_model as log_xgboost_model

import mlflow
from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.mlops.schema import RunSpec


def log_run(
    spec: RunSpec,
    model: BaselineModel,
    run_dir: Path,
) -> tuple[str, str]:
    mlflow.set_experiment(spec.experiment_name)
    parameters = {
        "horizon": spec.horizon,
        **{
            f"split_{name}_rows": spec.split_sizes[name]
            for name in ("train", "val", "test")
        },
        **{
            f"hyperparameter_{name}": value
            for name, value in spec.hyperparameters.items()
        },
    }
    tags = {
        str(name): str(value)
        for name, value in (spec.tags or {}).items()
    }
    model_info = None
    run_id: str | None = None
    with mlflow.start_run(run_name=spec.run_name) as active_run:
        mlflow.log_params(parameters)
        mlflow.set_tags(tags)
        mlflow.log_metrics(dict(spec.metrics))
        mlflow.log_artifacts(str(run_dir), artifact_path="training")
        model_info = log_xgboost_model(model.classifier, name="xgboost_model")
        run_id = active_run.info.run_id
    if run_id is None:
        raise RuntimeError("MLflow did not return an ID for the training run.")
    if model_info is None:
        raise RuntimeError("MLflow did not return a logged XGBoost model.")
    if not model_info.model_uri:
        raise RuntimeError("MLflow did not return a URI for the logged XGBoost model.")
    return run_id, model_info.model_uri
