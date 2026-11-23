from collections.abc import Iterator
from pathlib import Path

import pytest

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


def test_missing_named_file_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GUARDIAN_OPENSEARCH_CONFIG", str(tmp_path / "nope.yaml"))
    with pytest.raises(FileNotFoundError):
        get_opensearch_settings()


def test_shipped_file_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GUARDIAN_OPENSEARCH_CONFIG", raising=False)
    assert get_opensearch_settings().retention_days == 14


def test_local_file_targets_the_published_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the setup jobs run on the host, where only the loopback-published port resolves
    root = find_project_root()
    assert root is not None
    path = root / "config" / "opensearch.local.yaml"
    monkeypatch.setenv("GUARDIAN_OPENSEARCH_CONFIG", str(path))
    settings = get_opensearch_settings()
    assert (settings.host, settings.port) == ("localhost", 9200)
