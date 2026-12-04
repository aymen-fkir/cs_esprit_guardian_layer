"""Orchestrate one training run publication."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from mlflow.tracking import MlflowClient

import mlflow
from guardian_layer.ai.inference.model import BaselineModel
from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.mlops.publishing.registry import register_unchecked
from guardian_layer.mlops.publishing.run_logging import log_run
from guardian_layer.mlops.publishing.spec import build_run_spec
from guardian_layer.mlops.publishing.validation import validate_inputs
from guardian_layer.mlops.publishing.verification import verify_run
from guardian_layer.mlops.schema import TrainingPublication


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
    spec = build_run_spec(
        root,
        horizon,
        run_dir,
        dataset_uri,
        dataset_hash,
        split_sizes,
        hyperparameters,
        metrics,
    )
    configure_mlflow_authentication(root)
    run_id, model_uri = log_run(spec, model, run_dir)
    client = MlflowClient()
    with mlflow.start_run(run_id=run_id):
        verify_run(client, run_id, spec)
    version = register_unchecked(model_uri, spec.model_name)
    return TrainingPublication(
        run_id=run_id,
        experiment_name=spec.experiment_name,
        model_name=spec.model_name,
        model_version=version,
    )
