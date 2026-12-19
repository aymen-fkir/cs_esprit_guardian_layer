"""The API example in docs/ai/dataset_builder.md runs (#194: docs code is tested)."""

from __future__ import annotations

import re

import pytest
from dataset_builder_fakes import (
    MemoryObjectVerifier,
    MemoryUploader,
    StubLabeler,
    seed_readings,
)
from sqlalchemy import Engine, create_engine

import guardian_layer.ai.dataset_builder.storage as storage_mod
import guardian_layer.mlops.auth as auth_mod
import guardian_layer.mlops.orchestration.labeler as labeler_mod
import guardian_layer.storage.database as database_mod
import guardian_layer.training.datasets.client as client_mod
import guardian_layer.training.datasets.config as config_mod
from guardian_layer.storage import create_schema
from guardian_layer.utils.helpers import find_project_root

DOC = "docs/ai/dataset_builder.md"


class _Source:
    """Stands in for the MLflow labeler source; records the model asked for."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    def __call__(self, settings: object) -> _Source:
        return self

    def labeler_for(self, model_name: str) -> StubLabeler:
        self.asked.append(model_name)
        return StubLabeler(keys=["mean", "sample_count"])


def _api_example() -> str:
    root = find_project_root()
    assert root is not None
    text = (root / DOC).read_text(encoding="utf-8")
    api = text.split("## API", 1)[1]
    match = re.search(r"```python\n(.*?)```", api, flags=re.S)
    assert match is not None
    return match.group(1)


def _engine() -> Engine:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(engine)
    seed_readings(engine, hours=10)
    return engine


def test_api_example_builds_a_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = _engine()
    uploader = MemoryUploader()
    source = _Source()
    monkeypatch.setattr(database_mod, "make_engine", lambda: engine)
    monkeypatch.setattr(config_mod, "load_s3_settings", lambda root: None)
    monkeypatch.setattr(client_mod, "create_s3_client", lambda settings: None)
    monkeypatch.setattr(storage_mod, "S3Uploader", lambda client, bucket: uploader)
    monkeypatch.setattr(
        storage_mod,
        "S3ObjectVerifier",
        lambda client, bucket: MemoryObjectVerifier(uploader.objects),
    )
    monkeypatch.setattr(auth_mod, "configure_mlflow_authentication", lambda root: None)
    monkeypatch.setattr(labeler_mod, "labeler_source", source)

    namespace: dict[str, object] = {}
    exec(_api_example(), namespace)  # noqa: S102 - our own doc

    assert source.asked == ["short_window"]
    assert namespace["result"].row_count > 0  # type: ignore[attr-defined]
    assert len(uploader.objects) == 1
