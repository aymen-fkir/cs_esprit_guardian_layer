"""ensure: the deploy-on-approval webhook exists in MLflow, created or updated."""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from mlflow.store.entities.paged_list import PagedList

from guardian_layer.mlops.webhook.registration import WebhookRegistrar

NAME = "deploy-on-approval"
URL = "http://mlflow-webhook-receiver:8090/webhooks/mlflow"


@dataclass
class FakeWebhookClient:
    pages: list[list[SimpleNamespace]] = field(default_factory=lambda: [[]])
    calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def list_webhooks(
        self, max_results: int | None = None, page_token: str | None = None
    ) -> PagedList[SimpleNamespace]:
        index = int(page_token or 0)
        token = str(index + 1) if index + 1 < len(self.pages) else None
        return PagedList(self.pages[index], token)

    def create_webhook(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(("create", kwargs))
        return SimpleNamespace(webhook_id="new-id", **kwargs)

    def update_webhook(self, webhook_id: str, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(("update", {"webhook_id": webhook_id, **kwargs}))
        return SimpleNamespace(webhook_id=webhook_id, **kwargs)


def hook(name: str, webhook_id: str) -> SimpleNamespace:
    return SimpleNamespace(name=name, webhook_id=webhook_id)


def test_creates_when_missing() -> None:
    client = FakeWebhookClient(pages=[[hook("other", "o-1")]])
    assert WebhookRegistrar(client).ensure(NAME, URL, "s3cret") == "new-id"
    ((kind, args),) = client.calls
    assert kind == "create"
    assert args["name"] == NAME
    assert args["url"] == URL
    assert args["events"] == ["model_version_tag.set"]
    assert args["secret"] == "s3cret"
    assert args["status"] == "ACTIVE"


def test_updates_when_present_on_second_page() -> None:
    client = FakeWebhookClient(pages=[[hook("other", "o-1")], [hook(NAME, "w-7")]])
    assert WebhookRegistrar(client).ensure(NAME, URL, "s3cret") == "w-7"
    ((kind, args),) = client.calls
    assert kind == "update"
    assert args["webhook_id"] == "w-7"
    assert args["url"] == URL
    assert args["events"] == ["model_version_tag.set"]
    assert args["secret"] == "s3cret"
    assert args["status"] == "ACTIVE"
