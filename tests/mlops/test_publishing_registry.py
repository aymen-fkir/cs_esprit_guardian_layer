"""Registration through `publishing.registry` tags new versions unchecked (#142)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import mlflow
from guardian_layer.mlops.publishing import registry
from guardian_layer.models import ApprovalStatus
from guardian_layer.utils.config import get_settings


class _FakeClient:
    """Stores version tags like the registry does."""

    def __init__(self, tags: dict[str, str]) -> None:
        self.tags = tags

    def set_model_version_tag(
        self, model_name: str, version: str, key: str, value: str
    ) -> None:
        self.tags[key] = value

    def get_model_version(self, model_name: str, version: str) -> SimpleNamespace:
        return SimpleNamespace(tags=self.tags)


class _FakeRegister:
    """Stands in for `mlflow.register_model`; keeps the tags it was given."""

    def __init__(self, tags: dict[str, str]) -> None:
        self.tags = tags

    def __call__(self, uri: str, name: str, tags: dict[str, str]) -> SimpleNamespace:
        self.tags.update(tags)
        return SimpleNamespace(version="7")


def test_register_unchecked_tags_version(monkeypatch: pytest.MonkeyPatch) -> None:
    tags: dict[str, str] = {}
    monkeypatch.setattr(mlflow, "register_model", _FakeRegister(tags))
    monkeypatch.setattr(registry, "MlflowClient", lambda: _FakeClient(tags))

    version = registry.register_unchecked("runs:/r/model", "short_window")

    assert version == "7"
    assert tags == {get_settings().mlflow.approval_tag: ApprovalStatus.UNCHECKED.value}


def test_register_unchecked_raises_when_tag_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        mlflow,
        "register_model",
        _FakeRegister({}),  # the server dropped the tags: the version has none
    )
    monkeypatch.setattr(registry, "MlflowClient", lambda: _FakeClient({}))

    with pytest.raises(RuntimeError, match="unchecked"):
        registry.register_unchecked("runs:/r/model", "short_window")
