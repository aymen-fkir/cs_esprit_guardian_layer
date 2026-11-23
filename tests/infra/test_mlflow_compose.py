"""docker-compose.mlops.yml: the MLflow server and its helpers are wired the way #138
asks (secrets only, pinned images, local-only ports), checked without running Docker."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from guardian_layer.utils.helpers import find_project_root

MLOPS_FILE = "docker-compose.mlops.yml"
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


def test_root_compose_includes_mlops(root: Path) -> None:
    raw = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    assert MLOPS_FILE in raw["include"]


def test_mlops_uses_shared_network(mlops: dict[str, Any]) -> None:
    assert mlops["networks"]["shared-backend"]["external"] is True


def test_postgres_init_waits_for_healthy_postgres(mlops: dict[str, Any]) -> None:
    init = service(mlops, "mlflow-postgres-init")
    assert init["depends_on"]["postgres"]["condition"] == "service_healthy"
    assert init["restart"] == "no"


def test_postgres_init_reads_passwords_from_secrets(mlops: dict[str, Any]) -> None:
    init = service(mlops, "mlflow-postgres-init")
    assert {"postgres_password", "mlflow_db_password"} <= set(init["secrets"])
    assert "mlflow_db_password" in mlops["secrets"]
    # declared once, in docker-compose.monitoring.yml
    assert "postgres_password" not in mlops["secrets"]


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


def test_seaweedfs_is_local_only(mlops: dict[str, Any]) -> None:
    for name in ("seaweedfs", "seaweedfs-init"):
        assert service(mlops, name)["profiles"] == ["local-storage"], name
    for port in service(mlops, "seaweedfs")["ports"]:
        assert port.startswith("127.0.0.1:"), port


def test_seaweedfs_keys_come_from_secrets(mlops: dict[str, Any]) -> None:
    for name in ("seaweedfs", "seaweedfs-init"):
        assert {"s3_access_key", "s3_secret_key"} <= set(
            service(mlops, name)["secrets"]
        )
    assert {"s3_access_key", "s3_secret_key"} <= mlops["secrets"].keys()


def test_seaweedfs_data_is_persisted(mlops: dict[str, Any]) -> None:
    volumes = service(mlops, "seaweedfs")["volumes"]
    named = {v.split(":", 1)[0] for v in volumes if not v.startswith(".")}
    assert named and named <= mlops["volumes"].keys()


def test_seaweedfs_init_waits_for_healthy_seaweedfs(mlops: dict[str, Any]) -> None:
    init = service(mlops, "seaweedfs-init")
    assert init["depends_on"]["seaweedfs"]["condition"] == "service_healthy"
    assert init["restart"] == "no"
    assert "healthcheck" in service(mlops, "seaweedfs")


def test_mlflow_builds_from_repo_root(mlops: dict[str, Any]) -> None:
    # must match the "./mlflow/Dockerfile" arm in ci.yml (checked by tests/ci)
    assert service(mlops, "mlflow")["build"] == {
        "context": ".",
        "dockerfile": "mlflow/Dockerfile",
    }


def test_mlflow_restarts_and_has_healthcheck(mlops: dict[str, Any]) -> None:
    mlflow = service(mlops, "mlflow")
    assert mlflow["restart"] == "unless-stopped"
    assert "/health" in str(mlflow["healthcheck"]["test"])


def test_mlflow_port_is_local_only(mlops: dict[str, Any]) -> None:
    assert service(mlops, "mlflow")["ports"] == ["127.0.0.1:5000:5000"]


def test_mlflow_waits_for_its_stores(mlops: dict[str, Any]) -> None:
    depends = service(mlops, "mlflow")["depends_on"]
    assert depends["postgres"]["condition"] == "service_healthy"
    assert depends["mlflow-postgres-init"]["condition"] == (
        "service_completed_successfully"
    )
    assert depends["seaweedfs-init"]["condition"] == "service_completed_successfully"
    # without the local-storage profile (Supabase) mlflow must still start
    assert depends["seaweedfs-init"]["required"] is False


def test_mlflow_secrets(mlops: dict[str, Any]) -> None:
    assert {
        "mlflow_db_password",
        "mlflow_admin_password",
        "mlflow_flask_secret_key",
        "s3_access_key",
        "s3_secret_key",
    } <= set(service(mlops, "mlflow")["secrets"])
    assert {"mlflow_admin_password", "mlflow_flask_secret_key"} <= mlops[
        "secrets"
    ].keys()


def test_entrypoint_serves_artifacts_with_basic_auth(root: Path) -> None:
    text = (root / "mlflow/entrypoint.sh").read_text(encoding="utf-8")
    for part in (
        "exec mlflow server",
        "--serve-artifacts",
        "--app-name basic-auth",
        "--allowed-hosts",
        "MLFLOW_AUTH_CONFIG_PATH",
    ):
        assert part in text, part


def test_dockerfile_is_multi_stage(root: Path) -> None:
    lines = (root / "mlflow/Dockerfile").read_text(encoding="utf-8").splitlines()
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
    assert 'database_uri = $(ini_escape "$AUTH_DB_URI")' in text
    assert 'admin_password = $(ini_escape "$ADMIN_PASSWORD")' in text
    assert "s/%/%%/g" in text


def test_shell_scripts_have_unix_line_endings(root: Path) -> None:
    # sh in the containers fails on CRLF ("set: Illegal option -")
    for script in (
        "mlflow/entrypoint.sh",
        "scripts/provision-mlflow-postgres.sh",
        "scripts/provision-mlflow-users.sh",
        "scripts/provision-seaweedfs-bucket.sh",
        "scripts/seaweedfs-entrypoint.sh",
    ):
        assert b"\r\n" not in (root / script).read_bytes(), script
