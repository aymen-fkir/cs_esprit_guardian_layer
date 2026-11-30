"""MLflow authentication settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from guardian_layer.mlops.credentials import read_secret_file


@dataclass(frozen=True)
class MLflowAuthenticationSettings:
    tracking_uri: str
    username: str
    password: str


def load_mlflow_authentication_settings(root: Path) -> MLflowAuthenticationSettings:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if not tracking_uri:
        raise ValueError("MLFLOW_TRACKING_URI must point to the MLflow server.")
    username = os.environ.get("MLFLOW_TRACKING_USERNAME", "airflow").strip()
    if username != "airflow":
        raise ValueError(
            "Training runs must authenticate as the MLflow 'airflow' user."
        )
    password = os.environ.get("MLFLOW_TRACKING_PASSWORD", "").strip()
    if not password:
        password = read_secret_file(root, "mlflow_airflow_password.txt")
    return MLflowAuthenticationSettings(tracking_uri, username, password)


def configure_mlflow_authentication(root: Path) -> None:
    settings = load_mlflow_authentication_settings(root)
    os.environ["MLFLOW_TRACKING_URI"] = settings.tracking_uri
    os.environ["MLFLOW_TRACKING_USERNAME"] = settings.username
    os.environ["MLFLOW_TRACKING_PASSWORD"] = settings.password
