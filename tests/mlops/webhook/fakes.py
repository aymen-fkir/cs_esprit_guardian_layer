"""Airflow behind httpx.MockTransport, and webhook bodies signed the way MLflow does."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx
from mlflow.webhooks.delivery import (
    _generate_hmac_signature,  # pyright: ignore[reportPrivateUsage]
)

SECRET = "whsec-test"
PASSWORD = "pw"


@dataclass
class FakeAirflow:
    answer: Callable[[httpx.Request], httpx.Response] = field(
        default=lambda request: httpx.Response(200, json={"state": "queued"})
    )
    requests: list[httpx.Request] = field(default_factory=list)
    clients: list[httpx.Client] = field(default_factory=list)

    def factory(self, **kwargs: Any) -> httpx.Client:
        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            return self.answer(request)

        client = httpx.Client(transport=httpx.MockTransport(handler), **kwargs)
        self.clients.append(client)
        return client


def event(
    name: str = "short_window",
    version: str = "3",
    key: str = "approval_status",
    value: str = "approved",
) -> bytes:
    payload = {
        "entity": "model_version_tag",
        "action": "set",
        "timestamp": "2026-12-06T20:00:00+00:00",
        "data": {"name": name, "version": version, "key": key, "value": value},
    }
    return json.dumps(payload).encode()


def signed(
    body: bytes, secret: str = SECRET, timestamp: str | None = None
) -> dict[str, str]:
    stamp = str(int(time.time())) if timestamp is None else timestamp
    delivery = "delivery-1"
    return {
        "Content-Type": "application/json",
        "X-MLflow-Delivery-Id": delivery,
        "X-MLflow-Timestamp": stamp,
        "X-MLflow-Signature": _generate_hmac_signature(
            secret, delivery, stamp, body.decode()
        ),
    }
