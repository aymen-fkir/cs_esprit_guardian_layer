"""The docs/ai pages match where models live, and their detector example runs (#194)."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import mlflow
from guardian_layer.ai.inference import BaselineModel
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root

INFERENCE_DOC = "docs/ai/inference.md"
SENSORS = {"water_level-01", "water_level-02"}


def _text(doc: str) -> str:
    root = find_project_root()
    assert root is not None
    return (root / doc).read_text(encoding="utf-8")


def _detector_example() -> str:
    section = _text(INFERENCE_DOC).split("## How to run a detector on a window", 1)[1]
    match = re.search(r"```python\n(.*?)```", section, flags=re.S)
    assert match is not None
    return match.group(1)


def _short_window_model() -> BaselineModel:
    keys = (*get_settings().preprocess.counter_keys, *PreProcess().short_keys())
    classes = get_settings().inference.classes
    rng = np.random.default_rng(0)
    fitted = BaselineModel.fit(
        rng.normal(0.0, 1.0, (60, len(keys))),
        np.arange(60) % (len(classes) + 1),
        "none",
        0.5,
        keys,
        classes,
        params={"n_estimators": 2},
    )
    return BaselineModel(
        fitted.classifier, "none", 0.5, keys, classes, window_seconds=20.0
    )


class _Registry:
    """Stands in for MLflow; records the alias and the artifact asked for."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.asked: list[tuple[str, str]] = []

    def __call__(self) -> _Registry:
        return self

    def get_model_version_by_alias(self, name: str, alias: str) -> SimpleNamespace:
        self.asked.append((name, alias))
        return SimpleNamespace(run_id="run-1")

    def download_artifacts(self, *, run_id: str, artifact_path: str) -> str:
        self.asked.append((run_id, artifact_path))
        return str(self.folder)


@pytest.mark.parametrize("doc", [INFERENCE_DOC, "docs/ai/README.md"])
def test_docs_do_not_mention_the_models_folder(doc: str) -> None:
    assert re.search(r"(?<![\w/:])models/", _text(doc)) is None


def test_detector_example_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _short_window_model().save(tmp_path)
    registry = _Registry(tmp_path)
    monkeypatch.setattr(mlflow, "MlflowClient", registry)
    monkeypatch.setattr(
        mlflow.artifacts, "download_artifacts", registry.download_artifacts
    )

    namespace: dict[str, object] = {}
    exec(_detector_example(), namespace)  # noqa: S102 - our own doc

    assert registry.asked == [
        ("short_window", "production"),
        ("run-1", "training/model"),
    ]
    assert set(namespace["features"]) == SENSORS  # type: ignore[call-overload]
