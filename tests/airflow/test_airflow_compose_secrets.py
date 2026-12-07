"""Airflow stages MLflow/S3 secrets and shares logs with Fluent Bit (#139/#146)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from guardian_layer.utils.helpers import find_project_root

REQUIRED_SECRETS = {
    "mlflow_airflow_password": "./secrets/mlflow_airflow_password.txt",
    "s3_access_key": "./secrets/s3_access_key.txt",
    "s3_secret_key": "./secrets/s3_secret_key.txt",
}

OPTIONAL_HOST_SECRETS = ("smtp_password.txt", "gate_reviewers.txt")


def _load(filename: str) -> dict[str, Any]:
    root = find_project_root(Path(__file__).parent)
    assert root is not None
    return yaml.safe_load((root / filename).read_text())


def test_training_secrets_require_mlflow_and_s3_only() -> None:
    compose = _load("docker-compose.airflow.yml")
    for name, file in REQUIRED_SECRETS.items():
        assert compose["secrets"][name] == {"file": file}
    assert "smtp_password" not in compose["secrets"]
    assert "gate_reviewers" not in compose["secrets"]
    init = compose["services"]["training-secrets-init"]
    assert set(init["secrets"]) == set(REQUIRED_SECRETS)
    assert "./secrets:/host-secrets:ro" in init["volumes"]
    command = "\n".join(init["command"])
    for name in REQUIRED_SECRETS:
        assert f"cp /run/secrets/{name} /training-secrets/{name}.txt" in command
    for filename in OPTIONAL_HOST_SECRETS:
        assert f"/host-secrets/{filename}" in command


def test_airflow_logs_volume_and_project_match_fluent_bit() -> None:
    root_compose = _load("docker-compose.yml")
    assert "docker-compose.airflow.yml" in root_compose["include"]
    airflow = _load("docker-compose.airflow.yml")
    monitoring = _load("docker-compose.monitoring.yml")
    assert (
        airflow["volumes"]["airflow_logs"]["name"]
        == (monitoring["volumes"]["airflow_logs"]["name"])
    )
    assert (
        "./config:/opt/guardian-layer/config:ro"
        in (airflow["services"]["airflow"]["volumes"])
    )
