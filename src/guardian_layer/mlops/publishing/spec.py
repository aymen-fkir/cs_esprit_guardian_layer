"""Build pure training run specifications."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from guardian_layer.mlops.horizons import HORIZONS
from guardian_layer.mlops.provenance import airflow_context, git_commit
from guardian_layer.mlops.schema import DatasetRef, RunSpec
from guardian_layer.utils.config import get_settings

SPLIT_NAMES = ("train", "val", "test")


def build_run_spec(
    root: Path,
    horizon: str,
    run_dir: Path,
    dataset_uri: str,
    dataset_hash: str,
    split_sizes: Mapping[str, int],
    hyperparameters: Mapping[str, str | int | float | bool],
    metrics: Mapping[str, float],
) -> RunSpec:
    horizon_config = HORIZONS.get(horizon)
    if horizon_config is None:
        raise ValueError(f"Unsupported model-training horizon: {horizon!r}")
    settings = get_settings().mlflow
    experiment_name = f"{settings.training_experiment_prefix}-{horizon}"
    airflow_dag_id, airflow_run_id = airflow_context()
    parameters: dict[str, str | int | float | bool] = {
        "horizon": horizon,
        **{f"split_{name}_rows": split_sizes[name] for name in SPLIT_NAMES},
        **{f"hyperparameter_{name}": value for name, value in hyperparameters.items()},
    }
    tags = {
        "git_commit": git_commit(root),
        settings.dataset_uri_tag: dataset_uri,
        settings.dataset_hash_tag: dataset_hash,
        "airflow_dag_id": airflow_dag_id,
        "airflow_run_id": airflow_run_id,
    }
    return RunSpec(
        horizon=horizon,
        experiment_name=experiment_name,
        model_name=horizon_config.model_name,
        run_name=f"{horizon}-{run_dir.name}",
        dataset=DatasetRef(dataset_uri, dataset_hash),
        split_sizes=dict(split_sizes),
        hyperparameters={
            name.removeprefix("hyperparameter_"): value
            for name, value in parameters.items()
            if name.startswith("hyperparameter_")
        },
        metrics=dict(metrics),
        tags=tags,
    )
