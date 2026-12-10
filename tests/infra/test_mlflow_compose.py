"""compose/services/compose.mlops.yml: the MLflow server and its helpers are wired the
way #138 asks (Supabase stores, secrets only, pinned images, local-only ports), checked
without running Docker."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from guardian_layer.utils.helpers import find_project_root

MLOPS_FILE = "compose/services/compose.mlops.yml"
# env names that would hold a credential; *_FILE variants point at a secret instead
SECRET_WORDS = ("PASSWORD", "SECRET", "KEY")


@pytest.fixture(scope="module")
def root() -> Path:
    found = find_project_root()
    assert found is not None
    return found


@pytest.fixture(scope="module")
def mlops(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / MLOPS_FILE).read_text(encoding="utf-8"))


def service(mlops: dict[str, Any], name: str) -> dict[str, Any]:
    return mlops["services"][name]


def _include_paths(compose_data: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for inc in compose_data.get("include", []):
        if isinstance(inc, dict):
            raw_paths = inc.get("path", [])
            paths.extend([raw_paths] if isinstance(raw_paths, str) else list(raw_paths))
        else:
            paths.append(inc)
    return paths


def test_root_compose_includes_mlops(root: Path) -> None:
    raw = yaml.safe_load((root / "docker-compose.prod.yml").read_text(encoding="utf-8"))
    assert MLOPS_FILE in _include_paths(raw)


def test_mlops_uses_shared_network(mlops: dict[str, Any]) -> None:
    assert mlops["networks"]["shared-backend"]["external"] is True


def test_no_literal_secrets_in_environment(mlops: dict[str, Any]) -> None:
    for name, svc in mlops["services"].items():
        for key in svc.get("environment", {}):
            if key.endswith("_FILE"):
                continue
            assert not any(word in key for word in SECRET_WORDS), f"{name}: {key}"


def test_images_are_pinned(mlops: dict[str, Any]) -> None:
    for name, svc in mlops["services"].items():
        if "image" not in svc:
            continue
        image: str = svc["image"]
        tag = image.rsplit(":", 1)[-1] if ":" in image.split("/")[-1] else ""
        assert tag and tag != "latest", f"{name}: {image}"


def test_mlflow_builds_from_repo_root(mlops: dict[str, Any]) -> None:
    assert service(mlops, "mlflow")["build"] == {
        "context": "../..",
        "dockerfile": "container/Dockerfile.mlflow",
    }


def test_mlflow_restarts_and_has_healthcheck(mlops: dict[str, Any]) -> None:
    mlflow = service(mlops, "mlflow")
    assert mlflow["restart"] == "unless-stopped"
    assert "/health" in str(mlflow["healthcheck"]["test"])


def test_mlflow_port_is_local_only(mlops: dict[str, Any]) -> None:
    assert service(mlops, "mlflow")["ports"] == ["127.0.0.1:5000:5000"]


def test_mlflow_secrets(mlops: dict[str, Any]) -> None:
    assert {
        "mlflow_db_password",
        "mlflow_admin_password",
        "mlflow_flask_secret_key",
        "mlflow_webhook_encryption_key",
        "s3_access_key",
        "s3_secret_key",
    } <= set(service(mlops, "mlflow")["secrets"])
    assert {
        "mlflow_admin_password",
        "mlflow_flask_secret_key",
        "mlflow_webhook_encryption_key",
    } <= mlops["secrets"].keys()


def test_entrypoint_serves_artifacts_with_basic_auth(root: Path) -> None:
    text = (root / "mlflow/entrypoint.sh").read_text(encoding="utf-8")
    for part in (
        "exec mlflow server",
        "--serve-artifacts",
        "--app-name basic-auth",
        "--allowed-hosts",
        "MLFLOW_AUTH_CONFIG_PATH",
        "MLFLOW_WEBHOOK_SECRET_ENCRYPTION_KEY",
    ):
        assert part in text, part


def test_dockerfile_is_multi_stage(root: Path) -> None:
    lines = (
        (root / "container/Dockerfile.mlflow").read_text(encoding="utf-8").splitlines()
    )
    froms = [line for line in lines if line.startswith("FROM ")]
    assert len(froms) >= 2
    assert any(line.endswith(" AS builder") for line in froms)


def test_users_init_waits_for_healthy_mlflow(mlops: dict[str, Any]) -> None:
    init = service(mlops, "mlflow-users-init")
    assert init["depends_on"]["mlflow"]["condition"] == "service_healthy"
    assert init["restart"] == "no"
    assert {"mlflow_admin_password", "mlflow_airflow_password"} <= set(init["secrets"])
    assert "mlflow_airflow_password" in mlops["secrets"]


def test_users_script_treats_existing_user_as_success(root: Path) -> None:
    text = (root / "scripts/provision-mlflow-users.sh").read_text(encoding="utf-8")
    assert "RESOURCE_ALREADY_EXISTS" in text


def test_entrypoint_escapes_percent_in_auth_config(root: Path) -> None:
    # configparser reads "%" as interpolation: an unescaped percent-encoded password
    # crash-looped the server (InterpolationSyntaxError)
    text = (root / "mlflow/entrypoint.sh").read_text(encoding="utf-8")
    assert 'database_uri = $(ini_escape "$DB_URI")' in text
    assert 'admin_password = $(ini_escape "$ADMIN_PASSWORD")' in text
    assert "s/%/%%/g" in text


def test_shell_scripts_have_unix_line_endings(root: Path) -> None:
    # sh in the containers fails on CRLF ("set: Illegal option -")
    for script in (
        "mlflow/entrypoint.sh",
        "scripts/provision-mlflow-users.sh",
    ):
        assert b"\r\n" not in (root / script).read_bytes(), script


def test_only_mlflow_services_remain(mlops: dict[str, Any]) -> None:
    # Supabase holds the database and the bucket, so no local stand-ins are left;
    # Triton services and their repository volumes live in compose.triton.yml
    assert set(mlops["services"]) == {
        "mlflow",
        "mlflow-users-init",
        "mlflow-webhook-receiver",
        "mlflow-webhook-init",
    }
    assert "volumes" not in mlops


def test_mlflow_has_no_local_dependencies(mlops: dict[str, Any]) -> None:
    assert "depends_on" not in service(mlops, "mlflow")


def test_compose_never_requires_mlflow_values(root: Path) -> None:
    # the root compose includes this file, and other teams run it without
    # MLflow's .env values; ${VAR:?} would make their compose fail to parse
    assert ":?" not in (root / MLOPS_FILE).read_text(encoding="utf-8")


def test_mlflow_env_targets_supabase(mlops: dict[str, Any]) -> None:
    env = service(mlops, "mlflow")["environment"]
    assert "MLFLOW_AUTH_DB_NAME" not in env
    assert env["MLFLOW_DB_NAME"] == "${MLFLOW_DB_NAME:-postgres}"
    assert {
        "MLFLOW_DB_HOST",
        "MLFLOW_DB_USER",
        "MLFLOW_S3_ENDPOINT_URL",
        "AWS_DEFAULT_REGION",
    } <= env.keys()


def test_entrypoint_names_missing_settings(root: Path) -> None:
    # a missing Supabase value stops the server with a message naming it
    text = (root / "mlflow/entrypoint.sh").read_text(encoding="utf-8")
    for var in (
        "MLFLOW_DB_HOST",
        "MLFLOW_DB_USER",
        "MLFLOW_S3_ENDPOINT_URL",
        "AWS_DEFAULT_REGION",
    ):
        assert f"${{{var}:?" in text, var


def test_mlflow_fits_the_supabase_session_pool(
    root: Path, mlops: dict[str, Any]
) -> None:
    # Supabase's pooler (session mode) refuses a 16th client for mlflow_user; past
    # that, auth lookups failed and downloads got 401. Each worker opens three
    # engines (tracking, model registry, auth), each up to pool size + overflow
    # connections; the parent `mlflow server` process keeps 2 more (tracking and
    # registry, from its startup check). The job runner would add its own, so it
    # stays off (the project runs no MLflow jobs).
    env = service(mlops, "mlflow")["environment"]
    assert env["MLFLOW_SERVER_ENABLE_JOB_EXECUTION"] == "false"
    per_engine = int(env["MLFLOW_SQLALCHEMYSTORE_POOL_SIZE"]) + int(
        env["MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW"]
    )
    text = (root / "mlflow/entrypoint.sh").read_text(encoding="utf-8")
    workers = int(text.split("--workers ", 1)[1].split()[0])
    assert workers * 3 * per_engine + 2 <= 15


def secret_targets(svc: dict[str, Any]) -> dict[str, str]:
    return {secret["source"]: secret["target"] for secret in svc["secrets"]}


def test_mlflow_may_call_the_private_http_receiver(mlops: dict[str, Any]) -> None:
    env = service(mlops, "mlflow")["environment"]
    assert env["MLFLOW_WEBHOOK_ALLOWED_SCHEMES"] == "http,https"
    assert env["MLFLOW_WEBHOOK_ALLOW_PRIVATE_IPS"] == "true"


def test_webhook_receiver(mlops: dict[str, Any]) -> None:
    receiver = service(mlops, "mlflow-webhook-receiver")
    assert receiver["command"] == (
        "uvicorn guardian_layer.mlops.webhook.app:app --host 0.0.0.0 --port 8090"
    )
    # only MLflow calls it, over shared-backend
    assert "ports" not in receiver
    assert secret_targets(receiver) == {
        "mlflow_webhook_secret": "/app/secrets/mlflow_webhook_secret.txt",
        "airflow_webhook_password": "/app/secrets/airflow_webhook_password.txt",
    }
    assert "/health" in " ".join(receiver["healthcheck"]["test"])


def test_webhook_init_waits_for_healthy_mlflow(mlops: dict[str, Any]) -> None:
    init = service(mlops, "mlflow-webhook-init")
    assert init["depends_on"]["mlflow"]["condition"] == "service_healthy"
    assert init["restart"] == "no"
    assert secret_targets(init) == {
        "mlflow_admin_password": "/app/secrets/mlflow_admin_password.txt",
        "mlflow_webhook_secret": "/app/secrets/mlflow_webhook_secret.txt",
    }
    assert "ensure_webhook()" in " ".join(init["command"])


def test_webhook_services_log_info_as_json(mlops: dict[str, Any]) -> None:
    for name in ("mlflow-webhook-receiver", "mlflow-webhook-init"):
        env = service(mlops, name)["environment"]
        assert env["GUARDIAN_LAYER_LOG"] == "INFO", name
        assert env["GUARDIAN_LAYER_LOG_FORMAT"] == "json", name


def test_webhook_secrets_are_declared(mlops: dict[str, Any]) -> None:
    for name in (
        "mlflow_webhook_secret",
        "mlflow_webhook_encryption_key",
        "airflow_webhook_password",
    ):
        assert mlops["secrets"][name] == {"file": f"../../secrets/{name}.txt"}
