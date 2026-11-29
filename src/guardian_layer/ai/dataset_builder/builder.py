"""Dataset builder orchestration and compatibility facade."""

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


class LabelerResolver:
    """Resolve the default labeler from settings for a horizon."""

    def default_for(self, horizon: Horizon) -> Labeler:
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


class CoveragePolicy:
    """Coverage thresholds by horizon."""

    def minimum_for(self, horizon: Horizon) -> timedelta:
        settings = get_settings().dataset_builder
        hours = (
            settings.min_coverage_short_hours
            if horizon == "short"
            else settings.min_coverage_long_hours
        )
        return timedelta(hours=hours)


class DatasetBuildService:
    """Reusable class for the shared dataset build pipeline."""

    def __init__(
        self,
        *,
        labelers: LabelerResolver | None = None,
        coverage: CoveragePolicy | None = None,
    ) -> None:
        self._labelers = labelers or LabelerResolver()
        self._coverage = coverage or CoveragePolicy()

    def build(
        self,
        horizon: Horizon,
        end_time: datetime,
        *,
        engine: Engine,
        uploader: Uploader,
        labeler: Labeler | None = None,
        register_schema: bool = True,
    ) -> DatasetBuildResult:
        if horizon not in ("short", "long"):
            raise ValueError(f"horizon must be 'short' or 'long', got {horizon!r}")

        settings = get_settings().dataset_builder
        active = labeler or self._labelers.default_for(horizon)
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
                required=self._coverage.minimum_for(horizon),
                available=timedelta(0),
            )

        validate_features(windows, feature_keys)

        time_start = min(w.window_end for w in windows)
        time_end = max(w.window_end for w in windows)
        available = time_end - time_start
        required = self._coverage.minimum_for(horizon)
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
        object_path = self._object_path(
            horizon=horizon, hash_prefix=artifact.hash_prefix, time_end=time_end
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

    @staticmethod
    def _object_path(*, horizon: Horizon, hash_prefix: str, time_end: datetime) -> str:
        # Immutable object names preserve append-only dataset history.
        stamp = time_end.strftime("%Y%m%dT%H%M%SZ")
        return f"{horizon}/{hash_prefix}_{stamp}.parquet"


def build_dataset(
    horizon: Horizon,
    end_time: datetime,
    *,
    engine: Engine,
    uploader: Uploader,
    labeler: Labeler | None = None,
    register_schema: bool = True,
    builder_name: str | None = None,
) -> DatasetBuildResult:
    """Compatibility entrypoint routed through the builder registry."""
    from guardian_layer.ai.dataset_builder.factory import DatasetBuilderFactory

    settings = get_settings().dataset_builder
    selected = builder_name or settings.builder_name
    builder = DatasetBuilderFactory.create(selected)
    return builder.build(
        horizon,
        end_time,
        engine=engine,
        uploader=uploader,
        labeler=labeler,
        register_schema=register_schema,
    )
