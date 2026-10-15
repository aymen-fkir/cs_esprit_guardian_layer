"""The Postgres service in docker-compose.yml: no secrets committed, data persisted,
healthcheck present, and the anchor future services use to wait for it."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from guardian_layer.utils.helpers import find_project_root

DATA_DIR = "/var/lib/postgresql/data"
ENV_VARS = ("POSTGRES_PASSWORD", "POSTGRES_USER", "POSTGRES_DB")
ALL_ENV_VARS = (
    *ENV_VARS,
    "GUARDIAN_ELASTICSEARCH_URL",
    "ELASTIC_PASSWORD",
    "ELASTICSEARCH_PASSWORD",
)


@pytest.fixture(scope="module")
def root() -> Path:
    found = find_project_root()
    assert found is not None
    return found


@pytest.fixture(scope="module")
def compose(root: Path) -> dict[str, Any]:
    return yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def postgres(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"]["postgres"]


def test_credentials_come_from_env_vars_not_literals(postgres: dict[str, Any]):
    for name in ENV_VARS:
        assert postgres["environment"][name].startswith("${"), name


def test_password_is_required_and_has_no_default(postgres: dict[str, Any]):
    password = postgres["environment"]["POSTGRES_PASSWORD"]
    assert ":?" in password
    assert ":-" not in password and "=" not in password


def test_data_is_persisted_in_a_declared_named_volume(
    postgres: dict[str, Any], compose: dict[str, Any]
):
    assert f"postgres_data:{DATA_DIR}" in postgres["volumes"]
    assert "postgres_data" in compose["volumes"]


def test_healthcheck_uses_pg_isready(postgres: dict[str, Any]):
    command = " ".join(postgres["healthcheck"]["test"])
    assert "pg_isready" in command
    # $$ so the container shell expands them, not Compose on the host
    assert "$${POSTGRES_USER}" in command and "$${POSTGRES_DB}" in command


def test_port_is_published_on_localhost_only(postgres: dict[str, Any]):
    assert postgres["ports"] == ["127.0.0.1:5432:5432"]


def test_elasticsearch_requires_authentication_and_is_local_only(
    compose: dict[str, Any],
):
    elasticsearch = compose["services"]["elasticsearch"]
    environment = elasticsearch["environment"]
    assert environment["xpack.security.enabled"] == "true"
    assert environment["ELASTIC_PASSWORD"].startswith("${ELASTIC_PASSWORD:?")
    assert elasticsearch["ports"] == ["127.0.0.1:9200:9200"]
    healthcheck = " ".join(elasticsearch["healthcheck"]["test"])
    assert "curl -fsS -u elastic:$${ELASTIC_PASSWORD}" in healthcheck


def test_anchor_makes_a_service_wait_for_a_healthy_postgres(compose: dict[str, Any]):
    wait = compose["x-wait-for-postgres"]
    assert wait["depends_on"]["postgres"]["condition"] == "service_healthy"


def test_existing_services_are_untouched(compose: dict[str, Any]):
    assert {"kafka", "kafka-init"} <= compose["services"].keys()


def test_env_file_is_gitignored(root: Path):
    ignored = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in ignored


def test_env_example_lists_every_variable_with_an_empty_password(root: Path):
    lines = (root / ".env.example").read_text(encoding="utf-8").splitlines()
    values = dict(
        line.split("=", 1) for line in lines if line.strip() and line[0] != "#"
    )
    assert values.keys() == set(ALL_ENV_VARS)
    assert values["POSTGRES_PASSWORD"] == ""
    assert values["ELASTIC_PASSWORD"] == ""
    assert values["ELASTICSEARCH_PASSWORD"] == ""


def test_readme_documents_every_variable(root: Path):
    readme = (root / "README.md").read_text(encoding="utf-8")
    for name in ALL_ENV_VARS:
        assert f"`{name}`" in readme
