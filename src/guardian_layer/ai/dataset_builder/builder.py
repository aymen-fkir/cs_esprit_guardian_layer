"""Orchestrate build_dataset(horizon, end_time) (#140)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

from sqlalchemy import Engine

from guardian_layer.ai.dataset_builder.checkpoint import (
    load_checkpoint,
    save_artifact,
    save_checkpoint,
)
from guardian_layer.ai.dataset_builder.errors import InsufficientDataError
from guardian_layer.ai.dataset_builder.feature_schema import (
    register_feature_keys,
    resolve_feature_keys,
)
from guardian_layer.ai.dataset_builder.labeling import (
    BaselineModelLabeler,
    Labeler,
)
from guardian_layer.ai.dataset_builder.parquet_io import rows_to_parquet
from guardian_layer.ai.dataset_builder.reader import fetch_windows, validate_features
from guardian_layer.ai.dataset_builder.split import chronological_split
from guardian_layer.ai.dataset_builder.storage_upload import Uploader
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root

Horizon = Literal["short", "long"]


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


def _default_labeler(horizon: Horizon) -> Labeler:
    settings = get_settings().dataset_builder
    root = find_project_root() or Path.cwd()
    if horizon == "short":
        directory = root / settings.short_model_dir
        return BaselineModelLabeler.from_directory(
            directory, model_name="short_window", model_version="short_window"
        )
    directory = root / settings.long_model_dir
    return BaselineModelLabeler.from_directory(
        directory, model_name="long_window_24h", model_version="long_window_24h"
    )


def _min_coverage(horizon: Horizon) -> timedelta:
    settings = get_settings().dataset_builder
    hours = (
        settings.min_coverage_short_hours
        if horizon == "short"
        else settings.min_coverage_long_hours
    )
    return timedelta(hours=hours)


def build_dataset(
    horizon: Horizon,
    end_time: datetime,
    *,
    engine: Engine,
    uploader: Uploader,
    labeler: Labeler | None = None,
    register_schema: bool = True,
) -> DatasetBuildResult:
    """Build a labeled Parquet dataset and upload it; checkpoint only after verify."""
    if horizon not in ("short", "long"):
        raise ValueError(f"horizon must be 'short' or 'long', got {horizon!r}")

    settings = get_settings().dataset_builder
    active = labeler or _default_labeler(horizon)
    feature_keys = resolve_feature_keys(
        engine,
        model_name=active.model_name,
        model_version=active.model_version,
        source_table=settings.source_table,
        fallback_keys=list(active.keys),
    )
    if register_schema:
        register_feature_keys(
            engine,
            model_name=active.model_name,
            model_version=active.model_version,
            source_table=settings.source_table,
            feature_keys=feature_keys,
        )

    checkpoint = load_checkpoint(engine, horizon)
    windows = fetch_windows(
        engine,
        end_time=end_time,
        after_window_end=checkpoint.last_window_end,
        after_id=checkpoint.last_id,
    )
    if not windows:
        raise InsufficientDataError(
            horizon=horizon,
            required=_min_coverage(horizon),
            available=timedelta(0),
        )

    validate_features(windows, feature_keys)

    time_start = min(w.window_end for w in windows)
    time_end = max(w.window_end for w in windows)
    available = time_end - time_start
    required = _min_coverage(horizon)
    if available < required:
        raise InsufficientDataError(
            horizon=horizon, required=required, available=available
        )

    labeled = active.label(windows)
    split_rows = chronological_split(
        labeled,
        train_ratio=settings.split_train,
        val_ratio=settings.split_val,
    )
    artifact = rows_to_parquet(split_rows, feature_keys)

    object_path = (
        f"{horizon}/{artifact.hash_prefix}_{time_end.strftime('%Y%m%dT%H%M%SZ')}.parquet"
    )
    uri = uploader.upload(
        path=object_path, data=artifact.data, content_type="application/octet-stream"
    )
    if not uploader.exists(path=object_path):
        raise RuntimeError(f"upload verification failed for {object_path}")

    row_counts_split = dict(Counter(r.split for r in split_rows))
    row_counts_class = dict(Counter(r.labeled.label for r in split_rows))

    artifact_id = save_artifact(
        engine,
        uri=uri,
        content_hash=artifact.content_hash,
        horizon=horizon,
        feature_schema=feature_keys,
        label_model=active.model_name,
        label_model_version=active.model_version,
        row_counts_split=row_counts_split,
        row_counts_class=row_counts_class,
        time_start=time_start,
        time_end=time_end,
    )
    last = max(windows, key=lambda w: (w.window_end, w.id))
    save_checkpoint(
        engine,
        horizon=horizon,
        last_window_end=last.window_end,
        last_id=last.id,
    )

    return DatasetBuildResult(
        uri=uri,
        content_hash=artifact.content_hash,
        horizon=horizon,
        feature_schema=feature_keys,
        label_model=active.model_name,
        label_model_version=active.model_version,
        row_counts_split=row_counts_split,
        row_counts_class=row_counts_class,
        time_start=time_start,
        time_end=time_end,
        artifact_id=artifact_id,
        row_count=len(split_rows),
    )
