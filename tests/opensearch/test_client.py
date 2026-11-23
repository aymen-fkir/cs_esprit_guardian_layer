from pathlib import Path

import certifi
import httpx
import pytest
from tenacity import wait_none

from guardian_layer.opensearch.client import LogIndexSetup
from guardian_layer.opensearch.exceptions import (
    MissingSecretError,
    OpenSearchRequestError,
)
from guardian_layer.opensearch.main import build_client
from guardian_layer.opensearch.settings import OpenSearchSettings

SETTINGS = OpenSearchSettings.model_construct(
    host="h",
    port=9200,
    user="u",
    password_file=Path("p.txt"),
    ca_file=Path("ca.pem"),
    retention_days=14,
    policy_id="logs-retention",
    template_name="logs",
    index_pattern="logs-*",
    max_attempts=5,
    request_timeout_s=30.0,
)


class Script:
    """A MockTransport handler that replays canned responses and records requests."""

    def __init__(self, responses: list[httpx.Response | Exception]) -> None:
        self.queue = list(responses)
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def make_setup(script: Script) -> LogIndexSetup:
    http = httpx.Client(
        base_url="https://h:9200",
        transport=httpx.MockTransport(script),
    )
    return LogIndexSetup(http, SETTINGS, wait=wait_none())


def test_apply_policy_creates_when_missing() -> None:
    script = Script([httpx.Response(404), httpx.Response(201, json={})])
    result = make_setup(script).apply_policy()
    assert (result.name, result.action) == ("logs-retention", "created")
    assert [r.method for r in script.seen] == ["GET", "PUT"]
    assert "if_seq_no" not in script.seen[1].url.params


def test_apply_policy_updates_existing_with_seq_no() -> None:
    found = httpx.Response(200, json={"_seq_no": 7, "_primary_term": 1})
    script = Script([found, httpx.Response(200, json={})])
    assert make_setup(script).apply_policy().action == "updated"
    assert script.seen[1].url.params["if_seq_no"] == "7"
    assert script.seen[1].url.params["if_primary_term"] == "1"


def test_apply_template_created_when_missing() -> None:
    script = Script([httpx.Response(404), httpx.Response(200, json={})])
    assert make_setup(script).apply_template().action == "created"
    assert script.seen[1].url.path == "/_index_template/logs"


def test_apply_template_updated_when_present() -> None:
    script = Script([httpx.Response(200, json={}), httpx.Response(200, json={})])
    assert make_setup(script).apply_template().action == "updated"


def test_retries_503_then_succeeds() -> None:
    script = Script(
        [
            httpx.Response(503),
            httpx.Response(503),
            httpx.Response(404),
            httpx.Response(201),
        ]
    )
    assert make_setup(script).apply_policy().action == "created"
    assert len(script.seen) == 4  # the GET three times, then the PUT


def test_gives_up_after_five_attempts() -> None:
    script = Script([httpx.Response(429)] * 5)
    with pytest.raises(OpenSearchRequestError) as info:
        make_setup(script).apply_policy()
    assert info.value.status_code == 429
    assert len(script.seen) == 5


def test_attempts_come_from_the_settings() -> None:
    script = Script([httpx.Response(503)] * 2)
    http = httpx.Client(
        base_url="https://h:9200", transport=httpx.MockTransport(script)
    )
    settings = SETTINGS.model_copy(update={"max_attempts": 2})
    with pytest.raises(OpenSearchRequestError):
        LogIndexSetup(http, settings, wait=wait_none()).apply_policy()
    assert len(script.seen) == 2


def test_build_client_uses_the_settings_timeout(tmp_path: Path) -> None:
    secret = tmp_path / "pw.txt"
    secret.write_text("pw", encoding="utf-8")
    # any real CA bundle will do: the client is built, never used
    update = {
        "password_file": secret,
        "ca_file": Path(certifi.where()),
        "request_timeout_s": 7.5,
    }
    settings = SETTINGS.model_copy(update=update)
    with build_client(settings) as http:
        assert http.timeout.read == 7.5


def test_does_not_retry_400() -> None:
    script = Script([httpx.Response(404), httpx.Response(400, text="bad")])
    with pytest.raises(OpenSearchRequestError) as info:
        make_setup(script).apply_policy()
    assert info.value.status_code == 400
    assert info.value.body == "bad"
    assert len(script.seen) == 2  # the GET and one PUT


def test_retries_transport_errors() -> None:
    script = Script(
        [httpx.ConnectError("down"), httpx.ConnectError("down"), httpx.Response(404)]
        + [httpx.Response(201)]
    )
    assert make_setup(script).apply_policy().action == "created"
    assert len(script.seen) == 4


def test_build_client_rejects_empty_password_file(tmp_path: Path) -> None:
    secret = tmp_path / "pw.txt"
    secret.write_text("  \n", encoding="utf-8")
    settings = SETTINGS.model_copy(update={"password_file": secret})
    with pytest.raises(MissingSecretError):
        build_client(settings)


def test_build_client_rejects_missing_password_file(tmp_path: Path) -> None:
    settings = SETTINGS.model_copy(update={"password_file": tmp_path / "none.txt"})
    with pytest.raises(MissingSecretError):
        build_client(settings)
