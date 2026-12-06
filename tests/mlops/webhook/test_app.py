"""The receiver end to end: FastAPI TestClient (lifespan runs), Airflow faked."""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from guardian_layer.mlops.webhook import app as app_module
from guardian_layer.mlops.webhook.app import create_app
from guardian_layer.mlops.webhook.utils.schema import Receiver
from webhook.fakes import PASSWORD, SECRET, FakeAirflow, event, signed

URL = "/webhooks/mlflow"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "mlflow_webhook_secret.txt").write_text(SECRET, "utf-8")
    (tmp_path / "secrets" / "airflow_webhook_password.txt").write_text(
        PASSWORD, "utf-8"
    )
    return tmp_path


@pytest.fixture
def airflow() -> FakeAirflow:
    return FakeAirflow()


@pytest.fixture
def client(root: Path, airflow: FakeAirflow) -> Iterator[TestClient]:
    with TestClient(create_app(root=root, http_factory=airflow.factory)) as test:
        yield test


def post(client: TestClient, body: bytes, **header_changes: str) -> httpx.Response:
    headers = signed(body) | header_changes
    return client.post(URL, content=body, headers=headers)


def test_valid_approved_event_triggers_export(
    client: TestClient, airflow: FakeAirflow
) -> None:
    response = post(client, event())
    assert response.status_code == 200
    assert response.json() == {"status": "started"}
    (request,) = airflow.requests
    assert request.url.path == "/api/v1/dags/triton_export/dagRuns"
    assert json.loads(request.content) == {
        "dag_run_id": "approved__short_window__v3",
        "conf": {
            "model_name": "short_window",
            "version": "3",
            "environment": "production",
        },
    }
    login = base64.b64encode(f"webhook-receiver:{PASSWORD}".encode()).decode()
    assert request.headers["authorization"] == f"Basic {login}"


def test_handlers_and_receiver_live_at_module_level(client: TestClient) -> None:
    # review I4: no handlers nested in create_app; the dataclass lives in utils/schema
    endpoints = {
        route.path: route.endpoint
        for route in client.app.routes  # pyright: ignore[reportAttributeAccessIssue]
        if isinstance(route, APIRoute)
    }
    assert endpoints == {
        "/health": app_module.health,
        "/webhooks/mlflow": app_module.mlflow_webhook,
    }
    assert isinstance(client.app.state.receiver, Receiver)  # pyright: ignore[reportAttributeAccessIssue]


def test_wrong_signature_401(client: TestClient, airflow: FakeAirflow) -> None:
    body = event()
    headers = signed(body, secret="other")
    assert client.post(URL, content=body, headers=headers).status_code == 401
    assert airflow.requests == []


def test_stale_timestamp_401(client: TestClient, airflow: FakeAirflow) -> None:
    body = event()
    headers = signed(body, timestamp=str(int(time.time()) - 301))
    assert client.post(URL, content=body, headers=headers).status_code == 401
    assert airflow.requests == []


@pytest.mark.parametrize(
    "missing", ["X-MLflow-Signature", "X-MLflow-Timestamp", "X-MLflow-Delivery-Id"]
)
def test_missing_signature_headers_401(
    client: TestClient, airflow: FakeAirflow, missing: str
) -> None:
    body = event()
    headers = {k: v for k, v in signed(body).items() if k != missing}
    assert client.post(URL, content=body, headers=headers).status_code == 401
    assert airflow.requests == []


@pytest.mark.parametrize(
    "body",
    [event(value="pending"), event(key="other", value="approved")],
    ids=["other-value", "other-key"],
)
def test_other_tag_or_value_ignored_200(
    client: TestClient, airflow: FakeAirflow, body: bytes
) -> None:
    response = post(client, body)
    assert response.status_code == 200
    assert response.json() == {"status": "ignored"}
    assert airflow.requests == []


@pytest.mark.parametrize("name", ["staging_short_window", "../x"])
def test_model_not_allowed_400(
    client: TestClient, airflow: FakeAirflow, name: str
) -> None:
    assert post(client, event(name=name)).status_code == 400
    assert airflow.requests == []


def without_version() -> bytes:
    payload = json.loads(event())
    del payload["data"]["version"]
    return json.dumps(payload).encode()


@pytest.mark.parametrize(
    "body",
    [b"not json", without_version(), event(version="03")],
    ids=["not-json", "no-version", "leading-zero"],
)
def test_malformed_signed_body_400(
    client: TestClient, airflow: FakeAirflow, body: bytes
) -> None:
    # Review Focus 1: the signature is fine, the body is not
    assert post(client, body).status_code == 400
    assert airflow.requests == []


def test_airflow_409_is_200_already_started(
    client: TestClient, airflow: FakeAirflow
) -> None:
    airflow.answer = lambda request: httpx.Response(409)
    response = post(client, event())
    assert response.status_code == 200
    assert response.json() == {"status": "already started"}


def connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


def read_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize(
    "answer",
    [connect_error, read_timeout, lambda request: httpx.Response(502)],
    ids=["connect", "timeout", "502"],
)
def test_airflow_down_503(client: TestClient, airflow: FakeAirflow, answer) -> None:  # noqa: ANN001
    airflow.answer = answer
    assert post(client, event()).status_code == 503


def test_airflow_401_is_500(client: TestClient, airflow: FakeAirflow) -> None:
    airflow.answer = lambda request: httpx.Response(401)
    assert post(client, event()).status_code == 500


def test_health_200(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200


def test_lifespan_closes_client(root: Path, airflow: FakeAirflow) -> None:
    with TestClient(create_app(root=root, http_factory=airflow.factory)):
        (http,) = airflow.clients
        assert not http.is_closed
    assert http.is_closed


def test_missing_secret_fails_at_startup(tmp_path: Path, airflow: FakeAirflow) -> None:
    with pytest.raises(FileNotFoundError, match="mlflow_webhook_secret"):
        with TestClient(create_app(root=tmp_path, http_factory=airflow.factory)):
            pass
