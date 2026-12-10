from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from guardian_layer.opensearch.settings import (
    get_opensearch_settings,
    reset_opensearch_settings,
)
from guardian_layer.utils.helpers import find_project_root

YAML = """\
host: h
port: 9201
user: u
password_file: p.txt
ca_file: ca.pem
retention_days: 7
policy_id: pol
template_name: tpl
index_pattern: "x-*"
max_attempts: 3
request_timeout_s: 12.5
"""


@pytest.fixture(autouse=True)
def fresh_settings() -> Iterator[None]:
    reset_opensearch_settings()
    yield
    reset_opensearch_settings()


def test_settings_read_the_named_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "os.yaml"
    path.write_text(YAML, encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_OPENSEARCH_CONFIG", str(path))
    settings = get_opensearch_settings()
    assert (settings.host, settings.port, settings.retention_days) == ("h", 9201, 7)
    assert settings.index_pattern == "x-*"
    assert (settings.max_attempts, settings.request_timeout_s) == (3, 12.5)


def test_missing_named_file_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GUARDIAN_OPENSEARCH_CONFIG", str(tmp_path / "nope.yaml"))
    with pytest.raises(FileNotFoundError):
        get_opensearch_settings()


def test_shipped_file_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARDIAN_OPENSEARCH_CONFIG", raising=False)
    settings = get_opensearch_settings()
    assert settings.retention_days == 14
    assert (settings.max_attempts, settings.request_timeout_s) == (5, 30.0)


@pytest.mark.parametrize("timeout", ["0", ".nan", ".inf"])
def test_request_timeout_must_be_positive_and_finite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timeout: str
) -> None:
    path = tmp_path / "os.yaml"
    path.write_text(YAML.replace("12.5", timeout), encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_OPENSEARCH_CONFIG", str(path))
    with pytest.raises(ValidationError):
        get_opensearch_settings()


def test_local_file_targets_the_published_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the setup jobs run on the host, where only the loopback-published port resolves
    root = find_project_root()
    assert root is not None
    path = root / "config" / "opensearch.local.yaml"
    monkeypatch.setenv("GUARDIAN_OPENSEARCH_CONFIG", str(path))
    settings = get_opensearch_settings()
    assert (settings.host, settings.port) == ("localhost", 9201)
    # 9201, not 9200: the main stack's elasticsearch already publishes 9200
    compose = yaml.safe_load(
        (root / "compose/services/compose.opensearch-local.yml").read_text(
            encoding="utf-8"
        )
    )
    assert compose["services"]["opensearch"]["ports"] == ["127.0.0.1:9201:9200"]
