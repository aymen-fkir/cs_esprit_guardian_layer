"""The MLflow webhook body (model_version_tag.set), the trigger outcomes and the
receiver's state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from guardian_layer.utils.config import Settings

if TYPE_CHECKING:  # a runtime import would be circular: client imports this module
    import httpx

    from guardian_layer.mlops.webhook.client import AirflowClient


class TagSetData(BaseModel):
    name: str = Field(min_length=1)
    version: str = Field(pattern=r"^[1-9][0-9]*$")
    key: str
    value: str


class WebhookEvent(BaseModel):
    entity: str
    action: str
    timestamp: str
    data: TagSetData


class TriggerOutcome(StrEnum):
    STARTED = "started"
    ALREADY_STARTED = "already started"  # a repeat, or an MLflow retry


@dataclass(frozen=True, slots=True)
class ReceiverSetup:
    """What the lifespan builds the Receiver from; tests swap the root and http."""

    settings_loader: Callable[[], Settings]
    root: Path | None
    http_factory: Callable[..., httpx.Client]


@dataclass(frozen=True, slots=True)
class Receiver:
    secret: str
    replay_window_s: int
    approval_tag: str
    allowed_models: frozenset[str]
    airflow: AirflowClient
