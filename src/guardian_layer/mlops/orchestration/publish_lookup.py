"""Idempotent training publish lookup (#146)."""

from __future__ import annotations

from pathlib import Path

from mlflow.tracking import MlflowClient

from guardian_layer.mlops.auth import configure_mlflow_authentication
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root


def find_published_version(
    *,
    model_name: str,
    dag_id: str,
    run_id: str,
    dataset_uri: str | None = None,
    git_commit: str | None = None,
    root: Path | None = None,
) -> tuple[str, str] | None:
    """Return ``(run_id, version)`` if already registered for this run or dataset."""
    project = root or find_project_root(Path.cwd())
    if project is None:
        raise FileNotFoundError("no project root above the current directory")
    configure_mlflow_authentication(project)
    dataset_uri_tag = get_settings().mlflow.dataset_uri_tag
    client = MlflowClient()
    versions = client.search_model_versions(f"name = '{model_name}'")
    for version in versions:
        published_run_id = version.run_id
        if not published_run_id:
            continue
        run = client.get_run(published_run_id)
        tags = run.data.tags
        same_dag = tags.get("airflow_dag_id") == dag_id
        same_run = tags.get("airflow_run_id") == run_id
        if same_dag and same_run:
            return published_run_id, str(version.version)
        same_dataset = bool(dataset_uri) and tags.get(dataset_uri_tag) == dataset_uri
        same_commit = not git_commit or tags.get("git_commit") == git_commit
        if same_dag and same_dataset and same_commit:
            return published_run_id, str(version.version)
    return None
