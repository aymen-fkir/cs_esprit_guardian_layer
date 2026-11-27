import json

import httpx
import pytest
from tenacity import wait_none

from guardian_layer.opensearch.exceptions import OpenSearchRequestError
from guardian_layer.opensearch.local_init import create_ingest_role

# a fake password, built at runtime so secret scanners don't flag the fixture
FAKE_PASSWORD = "-".join(["not", "a", "real", "value"])


class Recorder:
    """A MockTransport handler that answers every request with one status."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        self.seen: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.seen.append(request)
        return httpx.Response(self.status_code, json={})


def run(recorder: Recorder) -> tuple[str, str]:
    http = httpx.Client(
        base_url="https://h:9200", transport=httpx.MockTransport(recorder)
    )
    result = create_ingest_role(http, "fluentbit", FAKE_PASSWORD, 5, wait=wait_none())
    return result.name, result.action


def test_puts_role_user_and_mapping() -> None:
    recorder = Recorder(201)
    assert run(recorder) == ("fluentbit_ingest", "created")
    assert [(r.method, r.url.path) for r in recorder.seen] == [
        ("PUT", "/_plugins/_security/api/roles/fluentbit_ingest"),
        ("PUT", "/_plugins/_security/api/internalusers/fluentbit"),
        ("PUT", "/_plugins/_security/api/rolesmapping/fluentbit_ingest"),
    ]
    role, user, mapping = (json.loads(r.content) for r in recorder.seen)
    assert role == {
        "cluster_permissions": ["indices:data/write/bulk"],
        "index_permissions": [
            {
                "index_patterns": ["logs-*"],
                # index only: no read, update or delete on the logs
                "allowed_actions": [
                    "indices:data/write/index",
                    "indices:data/write/bulk*",
                    "create_index",
                    "indices:admin/mapping/put",
                ],
            }
        ],
    }
    assert user == {"password": FAKE_PASSWORD}
    assert mapping == {"users": ["fluentbit"]}


def test_existing_role_reports_updated() -> None:
    assert run(Recorder(200)) == ("fluentbit_ingest", "updated")


def test_gives_up_after_the_given_attempts() -> None:
    recorder = Recorder(503)
    http = httpx.Client(
        base_url="https://h:9200", transport=httpx.MockTransport(recorder)
    )
    with pytest.raises(OpenSearchRequestError):
        create_ingest_role(http, "fluentbit", FAKE_PASSWORD, 2, wait=wait_none())
    assert len(recorder.seen) == 2
