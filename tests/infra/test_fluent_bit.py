"""Compose services write Docker json-file logs that Fluent Bit tails."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

COMPOSE_FILES = (
    "compose/services/compose.broker.yml",
    "compose/services/compose.processing.yml",
    "compose/services/compose.monitoring.yml",
    "compose/services/compose.triton.yml",
    "compose/services/compose.mlops.yml",
)


@pytest.mark.parametrize("name", COMPOSE_FILES)
def test_logging_anchor_is_json_file_with_service_attrs(root: Path, name: str) -> None:
    anchor = yaml.safe_load((root / name).read_text(encoding="utf-8"))["x-logging"]
    assert anchor["driver"] == "json-file"
    assert anchor["options"]["tag"] == "{{.Name}}"
    assert set(anchor["options"]["labels"].split(",")) == {
        "com.docker.compose.service",
        "com.docker.compose.project",
    }
    assert anchor["options"]["max-size"] == "10m"
    assert anchor["options"]["max-file"] == "5"


def test_every_service_except_fluent_bit_uses_the_anchor(
    compose: dict[str, Any],
) -> None:
    for name, service in compose["services"].items():
        if name != "fluent-bit":
            logging = service.get("logging", {})
            assert logging.get("driver") == "json-file", name
            assert {"tag", "labels"} <= logging["options"].keys(), name


def test_device_metadata_producer_no_longer_logs_to_elasticsearch_directly(
    compose: dict[str, Any],
) -> None:
    env = compose["services"]["device-metadata-producer"]["environment"]
    gone = {
        "GUARDIAN_ELASTICSEARCH_URL",
        "ELASTICSEARCH_USERNAME",
        "ELASTICSEARCH_PASSWORD",
    }
    assert not gone & env.keys()


def config_value(text: str, key: str) -> list[str]:
    """Values of a config key, matched case-insensitively whatever the spacing."""
    pattern = rf"^\s*{re.escape(key)}\s+(.+?)\s*$"
    return re.findall(pattern, text, flags=re.IGNORECASE | re.MULTILINE)


def test_fluent_bit_service_contract(compose: dict[str, Any]) -> None:
    fb = compose["services"]["fluent-bit"]
    assert re.fullmatch(
        r"cr\.fluentbit\.io/fluent/fluent-bit:\d+\.\d+\.\d+", fb["image"]
    )
    assert fb["restart"] == "unless-stopped" and "mem_limit" in fb
    assert "../../infra/fluent-bit:/fluent-bit/etc:ro" in fb["volumes"]
    assert "/var/lib/docker/containers:/var/lib/docker/containers:ro" in fb["volumes"]
    assert any(str(v).startswith("fluent_bit_state:") for v in fb["volumes"])
    assert "airflow_logs:/airflow-logs:ro" in fb["volumes"]
    assert {"opensearch_fluentbit_conf", "opensearch_ca"} <= set(fb["secrets"])
    assert "ports" not in fb
    assert fb["environment"]["GUARDIAN_COMPOSE_PROJECT"] == "root"
    assert {"tag", "labels"}.isdisjoint(fb["logging"]["options"])


def test_opensearch_secret_files_are_declared(compose: dict[str, Any]) -> None:
    secrets = compose["secrets"]
    assert secrets["opensearch_fluentbit_conf"]["file"].endswith(
        "secrets/opensearch_fluentbit.conf"
    )
    assert secrets["opensearch_ca"]["file"].endswith("secrets/opensearch_ca.pem")


def test_compose_project_name_matches_the_filter(
    root: Path, compose: dict[str, Any]
) -> None:
    fb = compose["services"]["fluent-bit"]
    for filename in ("docker-compose.dev.yml", "docker-compose.prod.yml"):
        name = yaml.safe_load((root / filename).read_text(encoding="utf-8"))["name"]
        assert fb["environment"]["GUARDIAN_COMPOSE_PROJECT"] == name, filename


def test_main_config_enables_health_and_includes_parts(root: Path) -> None:
    main = (root / "infra/fluent-bit/fluent-bit.conf").read_text(encoding="utf-8")
    assert config_value(main, "HTTP_Server") == ["On"]
    assert config_value(main, "Health_Check") == ["On"]
    assert config_value(main, "Parsers_File") == ["parsers.conf"]
    assert config_value(main, "@INCLUDE")[0] == "/run/secrets/opensearch_fluentbit_conf"
    assert {"inputs.conf", "filters.conf", "outputs.conf"} <= set(
        config_value(main, "@INCLUDE")
    )


def test_config_has_buffered_tail_inputs_and_verified_tls(root: Path) -> None:
    inputs = (root / "infra/fluent-bit/inputs.conf").read_text(encoding="utf-8")
    outputs = (root / "infra/fluent-bit/outputs.conf").read_text(encoding="utf-8")
    assert config_value(inputs, "Name") == ["tail", "tail"]  # docker + airflow
    assert len(config_value(inputs, "DB")) == 2
    assert config_value(inputs, "storage.type") == ["filesystem"] * 2
    assert config_value(outputs, "tls.verify")[0].lower() == "on"
    assert config_value(outputs, "storage.total_limit_size")
    assert config_value(outputs, "Logstash_Prefix_Key") == ["index_prefix"]


def test_parsers_file_defines_docker_and_json(root: Path) -> None:
    parsers = (root / "infra/fluent-bit/parsers.conf").read_text(encoding="utf-8")
    assert config_value(parsers, "Name") == ["docker", "json"]


def test_no_literal_credentials_in_fluent_bit_files(root: Path) -> None:
    for path in (root / "infra/fluent-bit").rglob("*.conf"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if "Passwd" in line:
                assert "${" in line, path


def test_local_opensearch_is_a_separate_project(root: Path) -> None:
    local = "compose/services/compose.opensearch-local.yml"
    data = yaml.safe_load((root / local).read_text(encoding="utf-8"))
    assert data["name"] == "opensearch-local"
    for filename in ("docker-compose.dev.yml", "docker-compose.prod.yml"):
        main = yaml.safe_load((root / filename).read_text(encoding="utf-8"))
        included: list[str] = []
        for inc in main.get("include", []):
            if isinstance(inc, dict):
                raw_paths = inc.get("path", [])
                included.extend(
                    [raw_paths] if isinstance(raw_paths, str) else list(raw_paths)
                )
            else:
                included.append(inc)
        assert local not in included, filename


def input_sections(root: Path) -> list[str]:
    inputs = (root / "infra/fluent-bit/inputs.conf").read_text(encoding="utf-8")
    return inputs.split("[INPUT]")[1:]


def test_tail_inputs_read_files_new_to_fluent_bit_from_the_start(root: Path) -> None:
    # without it, lines written while Fluent Bit is down to a new container are lost
    for section in input_sections(root):
        assert config_value(section, "Read_from_Head") == ["On"]


def test_tail_inputs_scan_often_and_skip_long_lines(root: Path) -> None:
    for section in input_sections(root):
        assert config_value(section, "Refresh_Interval") == ["5"]
        assert config_value(section, "Skip_Long_Lines") == ["On"]
        assert config_value(section, "Buffer_Max_Size") == ["256k"]


def test_test_config_runs_the_production_inputs(root: Path) -> None:
    test_conf = (root / "infra/fluent-bit/test/test.conf").read_text(encoding="utf-8")
    assert "[INPUT]" not in test_conf
    assert "/fluent-bit/etc/inputs.conf" in config_value(test_conf, "@INCLUDE")


def test_opensearch_output_retries_until_the_buffer_limit(root: Path) -> None:
    # an outage is bounded by storage.total_limit_size, not by a retry count
    outputs = (root / "infra/fluent-bit/outputs.conf").read_text(encoding="utf-8")
    opensearch = outputs.split("[OUTPUT]")[1]
    assert config_value(opensearch, "Name") == ["opensearch"]
    assert config_value(opensearch, "Retry_Limit") == ["no_limits"]
    assert config_value(opensearch, "storage.total_limit_size") == ["1G"]


def test_health_endpoint_listens_on_loopback_only(root: Path) -> None:
    main = (root / "infra/fluent-bit/fluent-bit.conf").read_text(encoding="utf-8")
    assert config_value(main, "HTTP_Listen") == ["127.0.0.1"]
