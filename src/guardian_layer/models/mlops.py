"""Types for the MLOps pipeline (#138, #144)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    # type-only: every service imports guardian_layer.models and must not load these
    import polars as pl
    from xgboost import XGBClassifier


class ApprovalStatus(StrEnum):
    """Values of a model version's approval tag in the MLflow registry.

    A new version starts as PENDING; a reviewer sets APPROVED or REJECTED in the
    MLflow UI, and later stages (#142 gate, #145 deploy) read it.
    """

    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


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
    """The downloaded XGBoost file, its MLflow format and its input/output sizes."""

    path: Path
    model_format: str
    num_feature: int
    num_class: int


@dataclass(frozen=True, slots=True)
class SourceModel:
    """A model version fetched from MLflow: reference, file, and the loaded model
    that gives the expected predictions."""

    ref: ModelRef
    file: ModelFile
    classifier: XGBClassifier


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
