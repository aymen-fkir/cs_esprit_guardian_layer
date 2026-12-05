"""Types of the Triton export (#144)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    import polars as pl

    from guardian_layer.mlops.triton.client import TritonClient
    from guardian_layer.mlops.triton.pipeline.compare import PredictionComparer
    from guardian_layer.mlops.triton.pipeline.expected import ExpectedResults
    from guardian_layer.mlops.triton.pipeline.model_config import ModelConfigRenderer
    from guardian_layer.mlops.triton.pipeline.repository import RepositoryBuilder
    from guardian_layer.mlops.triton.pipeline.sample import SplitSampler
    from guardian_layer.mlops.triton.pipeline.source import ModelSource
    from guardian_layer.mlops.triton.storage.publish import ExportPublisher


# a loaded model's class probabilities for float32 feature rows
Predictor = Callable[[npt.NDArray[np.float32]], npt.NDArray[Any]]


class ExportStatus(StrEnum):
    """Values of a model version's `triton_export` tag (#144); #145 deploys only
    VALIDATED versions."""

    VALIDATED = "validated"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class ModelRef:
    """Which registered model version is exported, and where its test data is."""

    model_name: str
    version: str
    run_id: str
    dataset_uri: str


@dataclass(frozen=True, slots=True)
class ModelFile:
    """The downloaded model file, its MLflow format and its input/output sizes."""

    path: Path
    model_format: str
    num_feature: int
    num_class: int


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """What a model loader returns: the file and the reference predictor."""

    file: ModelFile
    predict: Predictor


@dataclass(frozen=True, slots=True)
class SourceModel:
    """A model version fetched from MLflow: reference, file, and the predictor
    that gives the expected probabilities."""

    ref: ModelRef
    file: ModelFile
    predict: Predictor


@dataclass(frozen=True, slots=True)
class ExportSample:
    """Test rows both models predict on: float32 features in training column order."""

    features: npt.NDArray[np.float32]
    labels: pl.Series
    feature_names: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Comparison:
    """How close Triton came to the MLflow model on the sample."""

    rows: int
    max_abs_diff: float
    worst_row: int


@dataclass(frozen=True, slots=True)
class TritonExport:
    """Result of an export: where the validated artifacts are and their hash."""

    model_name: str
    version: str
    artifact_uri: str
    sha256: str
    reused: bool


@dataclass(frozen=True, slots=True)
class TritonErrorResponse:
    """An error answer from Triton; `error` is the text worth logging."""

    status_code: int
    body: str

    @property
    def error(self) -> str:
        """Triton's JSON `error` field, or the raw body when it is not JSON."""
        try:
            parsed = json.loads(self.body)
        except ValueError:
            return self.body
        if isinstance(parsed, dict) and "error" in parsed:
            return str(parsed["error"])
        return self.body


@dataclass(frozen=True, slots=True)
class ExportDependencies:
    """The steps an exporter runs, wired once by `export.build_dependencies`."""

    source: ModelSource
    sampler: SplitSampler
    builder: RepositoryBuilder
    renderer: ModelConfigRenderer
    triton: TritonClient
    comparer: PredictionComparer
    expected: ExpectedResults
    publisher: ExportPublisher
    max_batch_size: int
    atol: float
