"""The MLflow webhook body (model_version_tag.set) and the trigger outcomes."""

from enum import StrEnum

from pydantic import BaseModel, Field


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
