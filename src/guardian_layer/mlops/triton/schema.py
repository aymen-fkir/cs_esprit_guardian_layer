"""Types of the Triton export (#144)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from guardian_layer.mlops.model_loading.schema import ModelFile, Predictor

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
class SourceModel:
    """A model version fetched from MLflow: reference, file, the predictor
    that gives the expected probabilities, and its run's meta.json (#194)."""

    ref: ModelRef
    file: ModelFile
    predict: Predictor
    meta_path: Path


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
class ServedModel:
    """One entry of Triton's repository index: a model version and its state (#145)."""

    name: str
    version: str
    state: str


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
