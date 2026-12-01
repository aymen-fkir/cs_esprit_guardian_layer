"""Dataclasses for the dataset builder package."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

Horizon = Literal["short", "long"]


@dataclass(frozen=True, slots=True)
class WindowRow:
    """One sensor's features over one window, computed from processed_readings."""

    sensor_id: str
    window_start: datetime
    window_end: datetime
    features: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LabeledRow:
    window: WindowRow
    score: float
    label: str  # "normal" or anomaly class name
    model_name: str
    model_version: str


@dataclass(frozen=True, slots=True)
class SplitRow:
    labeled: LabeledRow
    split: str  # train | val | test


@dataclass(frozen=True, slots=True)
class ParquetArtifact:
    data: bytes
    content_hash: str  # full sha256 hex
    hash_prefix: str  # first 8 chars


@dataclass(frozen=True, slots=True)
class Checkpoint:
    horizon: str
    last_window_end: datetime | None  # end of the last window built


@dataclass(frozen=True, slots=True)
class PreparedBatch:
    """Labeled/split windows ready for a builder-specific serialize + upload step."""

    horizon: Horizon
    feature_keys: list[str]
    windows: list[WindowRow]
    split_rows: list[SplitRow]
    label_model: str
    label_model_version: str
    time_start: datetime
    time_end: datetime
    start_window_end: datetime | None  # the cursor this batch was read after


@dataclass(frozen=True, slots=True)
class DatasetBuildResult:
    uri: str
    content_hash: str
    horizon: str
    feature_schema: list[str]
    label_model: str
    label_model_version: str
    row_counts_split: dict[str, int]
    row_counts_class: dict[str, int]
    time_start: datetime
    time_end: datetime
    artifact_id: int
    row_count: int
