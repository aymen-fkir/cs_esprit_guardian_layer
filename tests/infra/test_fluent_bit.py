"""Compose services write Docker json-file logs that Fluent Bit tails."""

from pathlib import Path
from typing import Any

import pytest
import yaml

COMPOSE_FILES = (
    "docker-compose.broker.yml",
    "docker-compose.processing.yml",
    "docker-compose.monitoring.yml",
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
            assert service.get("logging", {}).get("driver") == "json-file", name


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
