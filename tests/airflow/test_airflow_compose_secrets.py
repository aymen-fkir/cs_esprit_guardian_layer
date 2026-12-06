"""The Airflow stack stages the gate's email secrets (#142) and the deploy's (#145)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from guardian_layer.utils.helpers import find_project_root

GATE_SECRETS = {
    "smtp_password": "./secrets/smtp_password.txt",
    "gate_reviewers": "./secrets/gate_reviewers.txt",
    "supabase_deploy_password": "./secrets/supabase_deploy_password.txt",
}


def _compose() -> dict[str, Any]:
    root = find_project_root(Path(__file__).parent)
    assert root is not None
    return yaml.safe_load((root / "docker-compose.airflow.yml").read_text())


def test_training_secrets_include_gate_email_files() -> None:
    compose = _compose()
    for name, file in GATE_SECRETS.items():
        assert compose["secrets"][name] == {"file": file}
    init = compose["services"]["training-secrets-init"]
    assert set(GATE_SECRETS) <= set(init["secrets"])
    command = "\n".join(init["command"])
    for name in GATE_SECRETS:
        assert f"cp /run/secrets/{name} /training-secrets/{name}.txt" in command


def test_airflow_passes_api_auth_and_supabase_settings() -> None:
    env = _compose()["services"]["airflow"]["environment"]
    # the webhook receiver logs in with basic auth; the UI keeps its session login
    assert env["AIRFLOW__API__AUTH_BACKENDS"] == (
        "airflow.api.auth.backend.basic_auth,airflow.api.auth.backend.session"
    )
    assert env["SUPABASE_URL"] == "${SUPABASE_URL:-}"
    assert env["SUPABASE_PUBLISHABLE_KEY"] == "${SUPABASE_PUBLISHABLE_KEY:-}"


def test_users_init_creates_the_webhook_user_once() -> None:
    compose = _compose()
    init = compose["services"]["airflow-users-init"]
    assert init["restart"] == "no"
    assert init["secrets"] == ["airflow_webhook_password"]
    assert compose["secrets"]["airflow_webhook_password"] == {
        "file": "./secrets/airflow_webhook_password.txt"
    }
    command = "\n".join(init["command"])
    # a rerun skips the user instead of failing on it
    assert "airflow users list | grep -q webhook-receiver ||" in command
    assert "--username webhook-receiver --role Op" in command
    assert "/run/secrets/airflow_webhook_password" in command
