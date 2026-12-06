"""The Airflow stack stages the comparison gate's email secrets (#142)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from guardian_layer.utils.helpers import find_project_root

GATE_SECRETS = {
    "smtp_password": "./secrets/smtp_password.txt",
    "gate_reviewers": "./secrets/gate_reviewers.txt",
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
