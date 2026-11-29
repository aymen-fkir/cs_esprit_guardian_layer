"""Shared dataset build orchestrator used by registered builders."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import Engine

from guardian_layer.ai.dataset_builder.errors import InsufficientDataError
from guardian_layer.ai.dataset_builder.pipeline.checkpoint import CheckpointStore
from guardian_layer.ai.dataset_builder.pipeline.feature_schema import FeatureRegistry
from guardian_layer.ai.dataset_builder.pipeline.labeling import (
    BaselineModelLabeler,
    Labeler,
)
from guardian_layer.ai.dataset_builder.pipeline.reader import WindowSource
from guardian_layer.ai.dataset_builder.pipeline.split import ChronologicalSplitter
from guardian_layer.ai.dataset_builder.schema import (
    DatasetBuildResult,
    Horizon,
    PreparedBatch,
    SplitRow,
    WindowRow,
)
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root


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
    """Shared prepare/persist orchestrator; builders own format-specific I/O."""

    def __init__(
        self,
        *,
        labelers: LabelerResolver | None = None,
        coverage: CoveragePolicy | None = None,
        windows: WindowSource | None = None,
        features: FeatureRegistry | None = None,
        splitter: ChronologicalSplitter | None = None,
        checkpoints: CheckpointStore | None = None,
    ) -> None:
        self._labelers = labelers or LabelerResolver()
        self._coverage = coverage or CoveragePolicy()
        self._windows = windows or WindowSource()
        self._features = features or FeatureRegistry()
        self._splitter = splitter or ChronologicalSplitter()
        self._checkpoints = checkpoints or CheckpointStore()

    def prepare(
        self,
        horizon: Horizon,
        end_time: datetime,
        *,
        engine: Engine,
        labeler: Labeler | None = None,
        register_schema: bool = True,
    ) -> PreparedBatch:
        if horizon not in ("short", "long"):
            raise ValueError(f"horizon must be 'short' or 'long', got {horizon!r}")

        active = self._resolve_labeler(horizon, labeler)
        feature_keys = self._resolve_features(
            engine, active=active, register_schema=register_schema
        )
        windows = self._load_windows(engine, horizon=horizon, end_time=end_time)
        self._windows.validate_features(windows, feature_keys)
        time_start, time_end = self._ensure_coverage(horizon, windows)
        split_rows = self._label_and_split(active, windows)

        return PreparedBatch(
            horizon=horizon,
            feature_keys=feature_keys,
            windows=windows,
            split_rows=split_rows,
            label_model=active.model_name,
            label_model_version=active.model_version,
            time_start=time_start,
            time_end=time_end,
        )

    def persist(
        self,
        engine: Engine,
        batch: PreparedBatch,
        *,
        uri: str,
        content_hash: str,
    ) -> DatasetBuildResult:
        return self._persist_success(
            engine, batch, uri=uri, content_hash=content_hash
        )

    def _resolve_labeler(
        self, horizon: Horizon, labeler: Labeler | None
    ) -> Labeler:
        return labeler or self._labelers.default_for(horizon)

    def _resolve_features(
        self,
        engine: Engine,
        *,
        active: Labeler,
        register_schema: bool,
    ) -> list[str]:
        settings = get_settings().dataset_builder
        feature_keys = self._features.resolve(
            engine,
            model_name=active.model_name,
            model_version=active.model_version,
            source_table=settings.source_table,
            fallback_keys=list(active.keys),
        )
        if register_schema:
            self._features.register(
                engine,
                model_name=active.model_name,
                model_version=active.model_version,
                source_table=settings.source_table,
                feature_keys=feature_keys,
            )
        return feature_keys

    def _load_windows(
        self,
        engine: Engine,
        *,
        horizon: Horizon,
        end_time: datetime,
    ) -> list[WindowRow]:
        checkpoint = self._checkpoints.load(engine, horizon)
        windows = self._windows.fetch(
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
        return windows

    def _ensure_coverage(
        self, horizon: Horizon, windows: list[WindowRow]
    ) -> tuple[datetime, datetime]:
        time_start = min(w.window_end for w in windows)
        time_end = max(w.window_end for w in windows)
        available = time_end - time_start
        required = self._coverage.minimum_for(horizon)
        if available < required:
            raise InsufficientDataError(
                horizon=horizon, required=required, available=available
            )
        return time_start, time_end

    def _label_and_split(
        self, active: Labeler, windows: list[WindowRow]
    ) -> list[SplitRow]:
        settings = get_settings().dataset_builder
        labeled = active.label(windows)
        return self._splitter.split(
            labeled,
            train_ratio=settings.split_train,
            val_ratio=settings.split_val,
        )

    def _persist_success(
        self,
        engine: Engine,
        batch: PreparedBatch,
        *,
        uri: str,
        content_hash: str,
    ) -> DatasetBuildResult:
        row_counts_split = dict(Counter(r.split for r in batch.split_rows))
        row_counts_class = dict(Counter(r.labeled.label for r in batch.split_rows))
        artifact_id = self._checkpoints.save_artifact(
            engine,
            uri=uri,
            content_hash=content_hash,
            horizon=batch.horizon,
            feature_schema=batch.feature_keys,
            label_model=batch.label_model,
            label_model_version=batch.label_model_version,
            row_counts_split=row_counts_split,
            row_counts_class=row_counts_class,
            time_start=batch.time_start,
            time_end=batch.time_end,
        )
        last = max(batch.windows, key=lambda w: (w.window_end, w.id))
        self._checkpoints.save(
            engine,
            horizon=batch.horizon,
            last_window_end=last.window_end,
            last_id=last.id,
        )
        return DatasetBuildResult(
            uri=uri,
            content_hash=content_hash,
            horizon=batch.horizon,
            feature_schema=batch.feature_keys,
            label_model=batch.label_model,
            label_model_version=batch.label_model_version,
            row_counts_split=row_counts_split,
            row_counts_class=row_counts_class,
            time_start=batch.time_start,
            time_end=batch.time_end,
            artifact_id=artifact_id,
            row_count=len(batch.split_rows),
        )
