"""Checks against a running MLflow server (#138). Skipped unless MLFLOW_TRACKING_URI
is set, because CI has no MLflow service; docs/mlflow-setup.md shows how to run them.
They log in as the `airflow` user (MLFLOW_TRACKING_USERNAME / _PASSWORD)."""

import os

import httpx
import pytest
from mlflow.tracking import MlflowClient

from guardian_layer.mlops.smoke_test import run_smoke_test
from guardian_layer.utils.config import get_settings

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "")

pytestmark = pytest.mark.skipif(
    not TRACKING_URI,
    reason="needs a running MLflow server (docs/mlflow-setup.md)",
)


def airflow_login() -> tuple[str, str]:
    return (
        os.environ.get("MLFLOW_TRACKING_USERNAME", ""),
        os.environ.get("MLFLOW_TRACKING_PASSWORD", ""),
    )


def test_health_needs_no_login() -> None:
    assert httpx.get(f"{TRACKING_URI}/health", timeout=10).status_code == 200


def test_unauthenticated_request_is_rejected() -> None:
    response = httpx.get(
        f"{TRACKING_URI}/api/2.0/mlflow/experiments/search",
        params={"max_results": 1},
        timeout=10,
    )
    assert response.status_code == 401


def test_airflow_cannot_create_users() -> None:
    response = httpx.post(
        f"{TRACKING_URI}/api/2.0/mlflow/users/create",
        json={"username": "not-allowed", "password": "not-allowed-1234"},
        auth=airflow_login(),
        timeout=10,
    )
    assert response.status_code == 403


def test_smoke_test_passes_and_leaves_only_the_run() -> None:
    settings = get_settings().mlflow
    client = MlflowClient()

    run_id = run_smoke_test(client, settings)

    assert client.get_run(run_id).info.status == "FINISHED"
    assert client.search_registered_models(f"name='{settings.model_name}'") == []
