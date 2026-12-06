"""POST /webhooks/mlflow: a signed approval starts triton_export (spec §3.1).

Answers are chosen for MLflow's retries: it retries 429 and 5xx only, so 503 when
Airflow is unreachable, 200 for anything that must not be sent again.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from guardian_layer.mlops.credentials import read_secret_file
from guardian_layer.mlops.webhook.client import AirflowClient
from guardian_layer.mlops.webhook.exceptions import (
    AirflowRejectedError,
    AirflowUnavailableError,
)
from guardian_layer.mlops.webhook.utils.helpers import verify_signature
from guardian_layer.mlops.webhook.utils.schema import WebhookEvent
from guardian_layer.utils.config import Settings, get_settings
from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

SECRET_FILE = "mlflow_webhook_secret.txt"
PASSWORD_FILE = "airflow_webhook_password.txt"
DELIVERY_HEADER = "X-MLflow-Delivery-Id"
TIMESTAMP_HEADER = "X-MLflow-Timestamp"
SIGNATURE_HEADER = "X-MLflow-Signature"
APPROVED = "approved"
ENVIRONMENT = "production"  # staging deploys are started by hand (runbook)


@dataclass(frozen=True, slots=True)
class Receiver:
    secret: str
    replay_window_s: int
    approval_tag: str
    allowed_models: frozenset[str]
    airflow: AirflowClient


def answer(status_code: int, status: str) -> JSONResponse:
    return JSONResponse({"status": status}, status_code=status_code)


def create_app(
    settings_loader: Callable[[], Settings] = get_settings,
    root: Path | None = None,
    http_factory: Callable[..., httpx.Client] = httpx.Client,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = settings_loader()
        hook = settings.mlflow_webhook
        base = root or find_project_root(Path.cwd())
        if base is None:
            raise FileNotFoundError("no project root above the current directory")
        secret = read_secret_file(base, SECRET_FILE)
        http = http_factory(
            base_url=hook.airflow_url,
            auth=(hook.airflow_user, read_secret_file(base, PASSWORD_FILE)),
            timeout=hook.request_timeout_s,
        )
        app.state.receiver = Receiver(
            secret=secret,
            replay_window_s=hook.replay_window_s,
            approval_tag=settings.mlflow.approval_tag,
            allowed_models=frozenset(
                settings.triton_deploy.environments[ENVIRONMENT].model_names
            ),
            airflow=AirflowClient(http, hook.export_dag_id),
        )
        logger.info("Webhook receiver ready, Airflow at %s", hook.airflow_url)
        try:
            yield
        finally:
            http.close()
            logger.info("Webhook receiver stopped")

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/webhooks/mlflow")
    async def mlflow_webhook(request: Request) -> JSONResponse:
        receiver: Receiver = request.app.state.receiver
        body = await request.body()  # the signature covers the raw bytes
        headers = request.headers
        if not verify_signature(
            receiver.secret,
            headers.get(DELIVERY_HEADER, ""),
            headers.get(TIMESTAMP_HEADER, ""),
            body,
            headers.get(SIGNATURE_HEADER, ""),
            now=time.time(),
            replay_window_s=receiver.replay_window_s,
        ):
            logger.warning("Webhook refused: bad or missing signature")
            return answer(401, "unauthorized")
        try:
            event = WebhookEvent.model_validate_json(body)
        except ValidationError as error:
            logger.warning(
                "Webhook refused: unreadable body (%d errors)", error.error_count()
            )
            return answer(400, "bad request")
        data = event.data
        if (event.entity, event.action) != ("model_version_tag", "set") or (
            data.key,
            data.value,
        ) != (receiver.approval_tag, APPROVED):
            logger.info("Webhook ignored: %s %s=%s", event.entity, data.key, data.value)
            return answer(200, "ignored")
        if data.name not in receiver.allowed_models:
            logger.warning("Webhook refused: %r is not a production model", data.name)
            return answer(400, "model not allowed")
        return await trigger(receiver, data.name, data.version)

    return app


async def trigger(receiver: Receiver, name: str, version: str) -> JSONResponse:
    run_id = f"approved__{name}__v{version}"
    conf = {
        "model_name": name,
        "version": version,
        "environment": ENVIRONMENT,
    }
    try:
        # httpx.Client blocks: off the event loop, so /health keeps answering
        outcome = await run_in_threadpool(
            receiver.airflow.trigger_dag_run, run_id, conf
        )
    except AirflowUnavailableError as error:
        logger.warning("Airflow unavailable for %s: %s", run_id, error)
        return answer(503, "airflow unavailable")
    except AirflowRejectedError as error:
        logger.error("Airflow rejected %s: %s", run_id, error)
        return answer(500, "airflow rejected the trigger")
    logger.info("Triton export %s: %s", run_id, outcome.value)
    return answer(200, outcome.value)


app = create_app()
