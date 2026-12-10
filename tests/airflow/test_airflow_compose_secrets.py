"""Airflow stages its secrets and shares logs with Fluent Bit (#139/#145/#146)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from guardian_layer.utils.helpers import find_project_root

REQUIRED_SECRETS = {
    "mlflow_airflow_password": "../../secrets/mlflow_airflow_password.txt",
    "s3_access_key": "../../secrets/s3_access_key.txt",
    "s3_secret_key": "../../secrets/s3_secret_key.txt",
    "supabase_deploy_password": "../../secrets/supabase_deploy_password.txt",
}

OPTIONAL_HOST_SECRETS = ("smtp_password.txt", "gate_reviewers.txt")
AIRFLOW_COMPOSE = "compose/services/compose.airflow.yml"
MONITORING_COMPOSE = "compose/services/compose.monitoring.yml"


def _load(filename: str) -> dict[str, Any]:
    root = find_project_root(Path(__file__).parent)
    assert root is not None
    return yaml.safe_load((root / filename).read_text())


def test_training_secrets_require_mlflow_s3_and_deploy_only() -> None:
    compose = _load(AIRFLOW_COMPOSE)
    for name, file in REQUIRED_SECRETS.items():
        assert compose["secrets"][name] == {"file": file}
    assert "smtp_password" not in compose["secrets"]
    assert "gate_reviewers" not in compose["secrets"]
    init = compose["services"]["training-secrets-init"]
    assert set(init["secrets"]) == set(REQUIRED_SECRETS)
    assert "../../secrets:/host-secrets:ro" in init["volumes"]
    command = "\n".join(init["command"])
    for name in REQUIRED_SECRETS:
        assert f"cp /run/secrets/{name} /training-secrets/{name}.txt" in command
    for filename in OPTIONAL_HOST_SECRETS:
        assert f"/host-secrets/{filename}" in command


def test_airflow_passes_api_auth_and_supabase_settings() -> None:
    env = _load(AIRFLOW_COMPOSE)["services"]["airflow"]["environment"]
    # the webhook receiver logs in with basic auth; the UI keeps its session login
    assert env["AIRFLOW__API__AUTH_BACKENDS"] == (
        "airflow.api.auth.backend.basic_auth,airflow.api.auth.backend.session"
    )
    assert env["SUPABASE_URL"] == "${SUPABASE_URL:-}"
    assert env["SUPABASE_PUBLISHABLE_KEY"] == "${SUPABASE_PUBLISHABLE_KEY:-}"


def test_users_init_creates_the_webhook_user_once() -> None:
    compose = _load(AIRFLOW_COMPOSE)
    init = compose["services"]["airflow-users-init"]
    assert init["restart"] == "no"
    assert init["secrets"] == ["airflow_webhook_password"]
    assert compose["secrets"]["airflow_webhook_password"] == {
        "file": "../../secrets/airflow_webhook_password.txt"
    }
    command = "\n".join(init["command"])
    # a rerun skips the user instead of failing on it
    assert "airflow users list | grep -q webhook-receiver ||" in command
    # User can start DAG runs; Op could also change connections and variables
    assert "--username webhook-receiver --role User" in command
    assert "/run/secrets/airflow_webhook_password" in command


def test_airflow_logs_volume_and_project_match_fluent_bit() -> None:
    prod_compose = _load("docker-compose.prod.yml")
    included: list[str] = []
    for inc in prod_compose.get("include", []):
        if isinstance(inc, dict):
            raw_paths = inc.get("path", [])
            included.extend(
                [raw_paths] if isinstance(raw_paths, str) else list(raw_paths)
            )
        else:
            included.append(inc)
    assert AIRFLOW_COMPOSE in included
    airflow = _load(AIRFLOW_COMPOSE)
    monitoring = _load(MONITORING_COMPOSE)
    assert (
        airflow["volumes"]["airflow_logs"]["name"]
        == (monitoring["volumes"]["airflow_logs"]["name"])
    )
    assert (
        "../../config:/opt/guardian-layer/config:ro"
        in (airflow["services"]["airflow"]["volumes"])
    )
