"""The Postgres service in docker-compose.yml: no secrets committed, data persisted,
healthcheck present, and the anchor future services use to wait for it."""

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

DATA_DIR = "/var/lib/postgresql/data"

POSTGRES_ENV_VARS = ("POSTGRES_USER", "POSTGRES_DB")
SECRET_FILES = (
    "postgres_password",
    "postgres_grafana_password",
    "elastic_grafana_password",
    "opensearch_grafana_password",
    "kafka_broker_password",
    "kafka_admin_password",
    "kafka_client_password",
)

ALL_ENV_VARS = (
    "POSTGRES_USER",
    "POSTGRES_DB",
    "ELASTIC_PASSWORD",
    "ELASTICSEARCH_PASSWORD",
    "OPENSEARCH_HOST",
    "OPENSEARCH_PORT",
    "OPENSEARCH_USER",
    "OPENSEARCH_GRAFANA_USER",
    "POSTGRES_GRAFANA_HOST",
    "POSTGRES_GRAFANA_PORT",
    "POSTGRES_GRAFANA_USER",
    "POSTGRES_GRAFANA_DB",
    "GUARDIAN_ELASTICSEARCH_URL",
    "GUARDIAN_LAYER_LOG",
    "GF_SECURITY_ADMIN_PASSWORD",
    "GUARDIAN_ROTATION_URL",
    "TWIN_ROTATION_URL",
    "BRAIN_ROTATION_URL",
)


@pytest.fixture(scope="module")
def postgres(compose: dict[str, Any]) -> dict[str, Any]:
    return compose["services"]["postgres"]


def test_credentials_come_from_env_vars_not_literals(postgres: dict[str, Any]):
    for name in POSTGRES_ENV_VARS:
        assert postgres["environment"][name].startswith("${"), name


def test_postgres_password_comes_from_docker_secret(postgres: dict[str, Any]):
    environment = postgres["environment"]

    assert environment["POSTGRES_PASSWORD_FILE"] == "/run/secrets/postgres_password"
    assert "POSTGRES_PASSWORD" not in environment
    assert "postgres_password" in postgres["secrets"]


def test_docker_secrets_are_declared(compose: dict[str, Any]):
    secrets = compose["secrets"]

    for name in SECRET_FILES:
        assert name in secrets
        assert Path(secrets[name]["file"]).name == f"{name}.txt"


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
    assert {
        "kafka-1",
        "kafka-2",
        "kafka-3",
        "kafka-init",
        "postgres",
    } <= compose["services"].keys()


def test_env_file_is_gitignored(root: Path):
    ignored = (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in ignored


def test_env_example_documents_settings_and_secret_files(root: Path):
    lines = (root / ".env.example").read_text(encoding="utf-8").splitlines()
    values = dict(
        line.split("=", 1)
        for line in lines
        if line.strip() and not line.lstrip().startswith("#")
    )

    assert values.keys() == set(ALL_ENV_VARS)
    assert values["ELASTIC_PASSWORD"] == ""
    assert values["ELASTICSEARCH_PASSWORD"] == ""
    assert values["GUARDIAN_ELASTICSEARCH_URL"] == ""
    assert values["GF_SECURITY_ADMIN_PASSWORD"] == ""

    content = "\n".join(lines)
    for name in SECRET_FILES:
        assert f"secrets/{name}.txt" in content


def test_readme_documents_postgres_settings_and_secrets(root: Path):
    readme = (root / "README.md").read_text(encoding="utf-8")
    readme_lower = readme.lower()

    for name in SECRET_FILES:
        assert f"{name}.txt" in readme

    assert "postgres" in readme_lower
    assert "secret" in readme_lower


def test_three_kafka_nodes_share_quorum(compose):
    services = compose["services"]
    nodes = [services[f"kafka-{i}"] for i in range(1, 4)]

    assert all(
        node["environment"]["CLUSTER_ID"] == nodes[0]["environment"]["CLUSTER_ID"]
        for node in nodes
    )
    assert [node["environment"]["KAFKA_NODE_ID"] for node in nodes] == [1, 2, 3]

    expected_voters = "1@kafka-1:9093,2@kafka-2:9093,3@kafka-3:9093"
    assert all(
        node["environment"]["KAFKA_CONTROLLER_QUORUM_VOTERS"] == expected_voters
        for node in nodes
    )


def test_kafka_replication_and_authorization(compose):
    kafka = compose["services"]["kafka-1"]["environment"]

    assert kafka["KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR"] == 3
    assert kafka["KAFKA_TRANSACTION_STATE_LOG_REPLICATION_FACTOR"] == 3
    assert kafka["KAFKA_TRANSACTION_STATE_LOG_MIN_ISR"] == 2
    assert kafka["KAFKA_MIN_INSYNC_REPLICAS"] == 2
    assert kafka["KAFKA_SASL_ENABLED_MECHANISMS"] == "PLAIN"
    assert (
        kafka["KAFKA_AUTHORIZER_CLASS_NAME"]
        == "org.apache.kafka.metadata.authorizer.StandardAuthorizer"
    )
    assert kafka["KAFKA_ALLOW_EVERYONE_IF_NO_ACL_FOUND"] == "false"


def test_each_kafka_node_has_its_own_volume(compose):
    for i in range(1, 4):
        service = compose["services"][f"kafka-{i}"]
        assert f"kafka{i}_data:/var/lib/kafka/data" in service["volumes"]
        assert f"kafka{i}_data" in compose["volumes"]


def test_kafka_init_service_exists(compose):
    assert "kafka-init" in compose["services"]


def test_grafana_is_local_only_and_uses_remote_backends(compose: dict[str, Any]):
    grafana = compose["services"]["grafana"]
    assert grafana["ports"] == ["127.0.0.1:3000:3000"]
    assert grafana["environment"]["GF_SECURITY_ADMIN_PASSWORD"].startswith(
        "${GF_SECURITY_ADMIN_PASSWORD:?"
    )
    assert grafana["environment"]["GF_INSTALL_PLUGINS"] == (
        "grafana-opensearch-datasource"
    )
    assert "postgres_grafana_password" in grafana["secrets"]
    assert "opensearch_grafana_password" in grafana["secrets"]
    assert "opensearch_ca" in grafana["secrets"]
    assert "postgres_password" not in grafana["secrets"]
    assert "elastic_grafana_password" not in grafana["secrets"]
    assert "depends_on" not in grafana
    assert "grafana_data" in compose["volumes"]


def test_grafana_postgres_datasource_points_at_supabase(
    root: Path, compose: dict[str, Any]
):
    grafana = compose["services"]["grafana"]["environment"]
    assert grafana["POSTGRES_GRAFANA_HOST"].startswith("${POSTGRES_GRAFANA_HOST:?")
    assert grafana["POSTGRES_GRAFANA_USER"].startswith("${POSTGRES_GRAFANA_USER:?")
    assert grafana["POSTGRES_GRAFANA_DB"].startswith("${POSTGRES_GRAFANA_DB")

    datasource = yaml.safe_load(
        (root / "infra/grafana/provisioning/datasources/datasources.yml").read_text(
            encoding="utf-8"
        )
    )["datasources"][1]
    assert datasource["uid"] == "guardian-postgres"
    assert datasource["url"] == "$POSTGRES_GRAFANA_HOST:$POSTGRES_GRAFANA_PORT"
    assert datasource["user"] == "$POSTGRES_GRAFANA_USER"
    assert datasource["jsonData"]["database"] == "$POSTGRES_GRAFANA_DB"
    assert datasource["jsonData"]["sslmode"] == "require"
    assert datasource["secureJsonData"]["password"] == "$POSTGRES_GRAFANA_PASSWORD"

    # Local Compose Postgres reader init remains for other stack uses; Grafana
    # no longer depends on it.
    service = compose["services"]["grafana-postgres-init"]
    assert service["environment"]["POSTGRES_GRAFANA_USER"] == "grafana_reader"
    assert set(service["secrets"]) == {
        "postgres_password",
        "postgres_grafana_password",
    }


def test_grafana_opensearch_datasource_is_provisioned(
    root: Path, compose: dict[str, Any]
):
    grafana = compose["services"]["grafana"]["environment"]
    assert grafana["OPENSEARCH_GRAFANA_URL"].startswith("https://${OPENSEARCH_HOST")
    assert "OPENSEARCH_GRAFANA_USER" in grafana
    assert "ELASTIC_PASSWORD" not in grafana
    assert "ELASTIC_GRAFANA_USER" not in grafana

    datasources = yaml.safe_load(
        (root / "infra/grafana/provisioning/datasources/datasources.yml").read_text(
            encoding="utf-8"
        )
    )["datasources"]
    assert datasources[0]["type"] == "grafana-opensearch-datasource"
    assert datasources[0]["uid"] == "guardian-opensearch"
    assert datasources[0]["basicAuthUser"] == "$OPENSEARCH_GRAFANA_USER"
    assert (
        datasources[0]["secureJsonData"]["basicAuthPassword"]
        == "$OPENSEARCH_GRAFANA_PASSWORD"
    )
    assert datasources[0]["jsonData"]["database"] == "logs-*"
    assert datasources[0]["jsonData"]["tlsAuthWithCACert"] is True
    assert "__OPENSEARCH_TLS_CA_CERT__" in (
        root / "infra/grafana/provisioning/datasources/datasources.yml"
    ).read_text(encoding="utf-8")

    entrypoint = (root / "infra/grafana/entrypoint.sh").read_text(encoding="utf-8")
    assert "opensearch_grafana_password" in entrypoint
    assert "opensearch_ca" in entrypoint
    assert "__OPENSEARCH_TLS_CA_CERT__" in entrypoint


def test_dashboard_review_fixes(root: Path):
    dashboard = json.loads(
        (root / "infra/grafana/dashboards/guardian-monitoring.json").read_text(
            encoding="utf-8"
        )
    )
    panels = {panel.get("title"): panel for panel in dashboard["panels"]}
    logs_by_level = panels["Logs by level"]
    assert logs_by_level["type"] == "piechart"
    level_target = logs_by_level["targets"][0]
    assert level_target["bucketAggs"][0]["field"] == "level"
    assert level_target["alias"] == "{{term level}}"
    assert all(agg["type"] != "date_histogram" for agg in level_target["bucketAggs"])
    top_containers = panels["Top containers"]["targets"][0]
    assert top_containers["bucketAggs"][0]["field"] == "container_name"
    assert top_containers["alias"] == "{{term container_name}}"
    assert panels["Top containers"]["options"]["reduceOptions"]["values"]
    assert logs_by_level["datasource"]["uid"] == "guardian-opensearch"
    assert logs_by_level["datasource"]["type"] == "grafana-opensearch-datasource"

    assert dashboard["time"] == {
        "from": "2004-02-01T00:00:00.000Z",
        "to": "now",
    }
    assert dashboard["refresh"] == "30s"
    for panel in dashboard["panels"]:
        assert "timeFrom" not in panel
        assert "timeTo" not in panel

    scores = panels["Verdict scores"]["targets"][0]["rawSql"]
    assert "sensor_id" in scores
    assert "score" in scores
    assert "public.model_outputs" in scores
    assert "window_end BETWEEN $__timeFrom()" in scores
    assert panels["Verdict scores"]["type"] == "table"
    assert panels["Anomalies by sensor"]["options"]["reduceOptions"]["values"]
    assert panels["Stored verdict details"]["targets"][0]["rawSql"].startswith(
        "SELECT\n  id,"
    )
    assert "Needs attention" not in panels
    assert "Attention detail" not in panels
    assert "Log explorer" in panels
    assert "Inventory" in panels

    cluster = next(
        variable
        for variable in dashboard["templating"]["list"]
        if variable["name"] == "cluster_id"
    )
    assert cluster["allValue"] == "'__all_clusters__'"
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            query = target.get("rawSql", "")
            assert "sensor_id IN (${sensor_id:sqlstring})" not in query
            assert "public.sensors" not in query
            assert "public.verdicts" not in query
            assert "quality_flags" not in query
            if query:
                assert (
                    "public.processed_readings" in query
                    or "public.model_outputs" in query
                )
            if "public.model_outputs" in query:
                assert "window_end BETWEEN $__timeFrom()" in query

    dashboard_docs = (root / "docs/dashboard.md").read_text(encoding="utf-8")
    assert "processed_readings" in dashboard_docs
    assert "model_outputs" in dashboard_docs
    assert "OpenSearch" in dashboard_docs
    assert "Supabase" in dashboard_docs
    assert "container_name" in dashboard_docs
    assert "Needs attention" not in dashboard_docs
    assert "Attention detail" not in dashboard_docs
    assert "guardian-elasticsearch" not in dashboard_docs
    variables = {variable["name"] for variable in dashboard["templating"]["list"]}
    assert "time_basis" not in variables
    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            query = target.get("rawSql", "")
            if "cluster_id IN (${cluster_id:sqlstring})" in query:
                assert "'__all_clusters__' IN (${cluster_id:sqlstring})" in query


def test_dockerfiles_are_centralized_in_container_directory(root: Path) -> None:
    dockerfiles = [
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file()
        and p.name.lower().startswith("dockerfile")
        and ".git" not in p.parts
        and ".venv" not in p.parts
    ]
    assert dockerfiles, "Expected at least one Dockerfile under container/"
    for rel in dockerfiles:
        assert rel.startswith("container/"), f"Dockerfile outside container/: {rel}"


def _include_paths(compose_data: dict[str, Any]) -> list[str]:
    paths: list[str] = []
    for inc in compose_data.get("include", []):
        if isinstance(inc, dict):
            raw = inc.get("path", [])
            paths.extend([raw] if isinstance(raw, str) else list(raw))
        else:
            paths.append(inc)
    return paths


def test_dev_and_prod_compose_entrypoints(root: Path) -> None:
    dev = yaml.safe_load((root / "docker-compose.dev.yml").read_text(encoding="utf-8"))
    prod = yaml.safe_load(
        (root / "docker-compose.prod.yml").read_text(encoding="utf-8")
    )

    assert dev["name"] == "root"
    assert prod["name"] == "root"

    dev_paths = _include_paths(dev)
    prod_paths = _include_paths(prod)

    assert "compose/services/compose.mock-twin.yml" in dev_paths
    assert "compose/env/processing.dev.yml" in dev_paths
    assert "compose/env/monitoring.dev.yml" in dev_paths
    assert "compose/env/triton.dev.yml" in dev_paths
    assert "compose/services/compose.opensearch-local.yml" not in dev_paths

    assert "compose/services/compose.broker.yml" not in prod_paths
    assert "compose/services/compose.mock-twin.yml" not in prod_paths
    assert "compose/services/compose.opensearch-local.yml" not in prod_paths
    for overlay in (
        "compose/env/processing.prod.yml",
        "compose/env/monitoring.prod.yml",
        "compose/env/triton.prod.yml",
        "compose/env/mlops.prod.yml",
        "compose/env/airflow.prod.yml",
    ):
        assert overlay in prod_paths

    for rel in (*dev_paths, *prod_paths):
        assert (root / rel).is_file(), f"Missing included compose file: {rel}"

    prod_proc = yaml.safe_load(
        (root / "compose/env/processing.prod.yml").read_text(encoding="utf-8")
    )["services"]
    assert prod_proc["vault-agent"]["environment"]["ENVIRONMENT"] == "prod"
    assert prod_proc["vault-agent"]["environment"]["VAULT_SKIP_VERIFY"] == "false"
    assert prod_proc["jobmanager"]["environment"]["JWE_DECRYPT"] == "true"
    assert prod_proc["jobmanager"]["environment"]["JWE_ENCRYPT_OUTPUT"] == "true"
    assert prod_proc["action-taker"]["environment"]["ACTION_TAKER_DRY_RUN"] == "false"
    assert "volumes" not in prod_proc["action-taker"]
    for kafka_svc in (
        "jobmanager",
        "taskmanager",
        "job-submitter",
        "raw-ingestor-submitter",
        "static-check-submitter",
        "model-inference-submitter",
        "action-taker",
    ):
        assert prod_proc[kafka_svc]["environment"]["KAFKA_BOOTSTRAP"].startswith(
            "${KAFKA_BOOTSTRAP:?"
        ), kafka_svc


def test_grafana_switches_between_dev_local_and_prod_remote_backends(
    root: Path,
) -> None:
    dev_mon = yaml.safe_load(
        (root / "compose/env/monitoring.dev.yml").read_text(encoding="utf-8")
    )["services"]["grafana"]
    prod_mon = yaml.safe_load(
        (root / "compose/env/monitoring.prod.yml").read_text(encoding="utf-8")
    )["services"]["grafana"]

    assert dev_mon["environment"]["ENVIRONMENT"] == "dev"
    assert dev_mon["environment"]["POSTGRES_GRAFANA_HOST"] == "postgres"
    assert dev_mon["environment"]["ELASTIC_GRAFANA_URL"] == "http://elasticsearch:9200"
    assert "elastic_grafana_password" in dev_mon["secrets"]
    assert (
        dev_mon["depends_on"]["grafana-postgres-init"]["condition"]
        == "service_completed_successfully"
    )
    assert (
        dev_mon["depends_on"]["grafana-elasticsearch-init"]["condition"]
        == "service_completed_successfully"
    )
    assert prod_mon["environment"]["ENVIRONMENT"] == "prod"

    dev_ds = yaml.safe_load(
        (root / "infra/grafana/provisioning/datasources.dev.yml").read_text(
            encoding="utf-8"
        )
    )
    assert dev_ds["deleteDatasources"] == [{"name": "OpenSearch", "orgId": 1}]
    by_uid = {ds["uid"]: ds for ds in dev_ds["datasources"]}
    assert by_uid["guardian-elasticsearch"]["type"] == "elasticsearch"
    assert by_uid["guardian-elasticsearch"]["jsonData"]["index"] == "guardian-logs"
    assert by_uid["guardian-postgres"]["jsonData"]["sslmode"] == "disable"

    entrypoint = (root / "infra/grafana/entrypoint.sh").read_text(encoding="utf-8")
    assert 'if [ "$ENV_MODE" = "dev" ]; then' in entrypoint
    assert "datasources.dev.yml" in entrypoint
    assert "elastic_grafana_password" in entrypoint
    assert "level.keyword" in entrypoint
    assert "logger.keyword" in entrypoint


def test_prod_monitoring_decouples_local_elasticsearch(
    root: Path, compose: dict[str, Any]
) -> None:
    base_fb = compose["services"]["fluent-bit"]
    assert "depends_on" not in base_fb

    dev_mon = yaml.safe_load(
        (root / "compose/env/monitoring.dev.yml").read_text(encoding="utf-8")
    )["services"]
    assert (
        dev_mon["fluent-bit"]["depends_on"]["elasticsearch"]["condition"]
        == "service_healthy"
    )

    prod_mon = yaml.safe_load(
        (root / "compose/env/monitoring.prod.yml").read_text(encoding="utf-8")
    )["services"]
    assert prod_mon["elasticsearch"]["profiles"] == ["local-elasticsearch"]
    assert prod_mon["grafana-elasticsearch-init"]["profiles"] == ["local-elasticsearch"]
    assert prod_mon["fluent-bit"]["command"] == [
        "-c",
        "/fluent-bit/etc/fluent-bit.prod.conf",
    ]

    prod_outputs = (root / "infra/fluent-bit/outputs.prod.conf").read_text(
        encoding="utf-8"
    )
    prod_filters = (root / "infra/fluent-bit/filters.prod.conf").read_text(
        encoding="utf-8"
    )
    assert "Name                    opensearch" in prod_outputs
    assert "elasticsearch" not in prod_outputs.lower()
    assert "es.copy" not in prod_filters
