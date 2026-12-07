"""Train + publish step for the training DAGs (#146)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from guardian_layer.mlops.orchestration.publish_lookup import find_published_version
from guardian_layer.mlops.provenance import airflow_context
from guardian_layer.training.datasets.download import download_dataset_uri
from guardian_layer.utils.helpers import find_project_root


def run_train_and_publish(
    *,
    horizon: str,
    model_name: str,
    dataset_uri: str,
    git_commit: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Download the built dataset, train, and publish (skip if already published)."""
    # Imported lazily: nbformat is a training-image dependency.
    from guardian_layer.mlops.run_training_notebook import execute_training_notebook

    project = root or find_project_root(Path.cwd())
    if project is None:
        raise FileNotFoundError("no project root above the current directory")
    dag_id, run_id = airflow_context()
    existing = find_published_version(
        model_name=model_name,
        dag_id=dag_id,
        run_id=run_id,
        dataset_uri=dataset_uri,
        git_commit=git_commit,
        root=project,
    )
    if existing is not None:
        published_run_id, version = existing
        return {
            "skipped": True,
            "horizon": horizon,
            "model_name": model_name,
            "run_id": published_run_id,
            "model_version": version,
            "dataset_uri": dataset_uri,
        }

    downloaded = download_dataset_uri(project, dataset_uri)
    env_updates = {
        "GUARDIAN_TRAINING_DATASET": str(downloaded.path),
        "GUARDIAN_TRAINING_DATASET_URI": dataset_uri,
    }
    if git_commit:
        env_updates["GIT_COMMIT"] = git_commit
    previous = {key: os.environ.get(key) for key in env_updates}
    os.environ.update(env_updates)
    try:
        execute_training_notebook(horizon)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    published = find_published_version(
        model_name=model_name,
        dag_id=dag_id,
        run_id=run_id,
        dataset_uri=dataset_uri,
        git_commit=git_commit,
        root=project,
    )
    if published is None:
        raise RuntimeError(
            f"training finished but no MLflow version for {model_name} "
            f"with airflow_dag_id={dag_id!r} airflow_run_id={run_id!r}"
        )
    published_run_id, version = published
    return {
        "skipped": False,
        "horizon": horizon,
        "model_name": model_name,
        "run_id": published_run_id,
        "model_version": version,
        "dataset_uri": dataset_uri,
    }
