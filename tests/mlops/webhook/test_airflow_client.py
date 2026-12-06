"""AirflowClient: one trigger attempt, Airflow's answer mapped for MLflow's retries."""

import json

import httpx
import pytest

from guardian_layer.mlops.webhook.client import AirflowClient
from guardian_layer.mlops.webhook.exceptions import (
    AirflowRejectedError,
    AirflowUnavailableError,
)
from guardian_layer.mlops.webhook.utils.schema import TriggerOutcome
from webhook.fakes import FakeAirflow

CONF = {"model_name": "short_window", "version": "3", "environment": "production"}


def trigger(airflow: FakeAirflow) -> TriggerOutcome:
    client = AirflowClient(
        airflow.factory(base_url="http://airflow:8080"), "triton_export"
    )
    return client.trigger_dag_run("approved__short_window__v3", CONF)


def test_trigger_posts_run_id_and_conf() -> None:
    airflow = FakeAirflow()
    assert trigger(airflow) is TriggerOutcome.STARTED
    (request,) = airflow.requests
    assert request.method == "POST"
    assert request.url.path == "/api/v1/dags/triton_export/dagRuns"
    assert json.loads(request.content) == {
        "dag_run_id": "approved__short_window__v3",
        "conf": CONF,
    }


def test_409_is_already_started() -> None:
    airflow = FakeAirflow(answer=lambda r: httpx.Response(409))
    assert trigger(airflow) is TriggerOutcome.ALREADY_STARTED


def connect_error(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


def read_timeout(request: httpx.Request) -> httpx.Response:
    raise httpx.ReadTimeout("slow", request=request)


@pytest.mark.parametrize(
    "answer",
    [connect_error, read_timeout, lambda r: httpx.Response(502)],
    ids=["connect", "timeout", "502"],
)
def test_unreachable_or_5xx_is_unavailable(answer) -> None:  # noqa: ANN001
    airflow = FakeAirflow(answer=answer)
    with pytest.raises(AirflowUnavailableError):
        trigger(airflow)
    assert len(airflow.requests) == 1  # one attempt: MLflow retries


@pytest.mark.parametrize("status", [401, 403, 404])
def test_other_4xx_is_rejected(status: int) -> None:
    airflow = FakeAirflow(answer=lambda r: httpx.Response(status, text="nope"))
    with pytest.raises(AirflowRejectedError, match=str(status)):
        trigger(airflow)
