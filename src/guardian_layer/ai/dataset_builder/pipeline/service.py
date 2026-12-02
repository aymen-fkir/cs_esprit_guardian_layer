"""Shared dataset build orchestrator used by registered builders."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path

from sqlalchemy import Engine

from guardian_layer.ai.dataset_builder.errors import InsufficientDataError
from guardian_layer.ai.dataset_builder.pipeline.checkpoint import CheckpointStore
from guardian_layer.ai.dataset_builder.pipeline.feature_schema import FeatureRegistry
from guardian_layer.ai.dataset_builder.pipeline.labeling import (
    BaselineModelLabeler,
    Labeler,
    model_version_of,
)
from guardian_layer.ai.dataset_builder.pipeline.reader import ReadingSource
from guardian_layer.ai.dataset_builder.pipeline.split import ChronologicalSplitter
from guardian_layer.ai.dataset_builder.pipeline.windowing import WindowFeatures
from guardian_layer.ai.dataset_builder.schema import (
    DatasetBuildResult,
    Horizon,
    PreparedBatch,
    SplitRow,
    WindowRow,
)
from guardian_layer.ai.datasets.windows import process_window
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import LongPreProcess, process_long_window
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.storage.models import ProcessedReading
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
                directory,
                model_name="short_window",
                model_version=model_version_of(directory),
            )
        directory = root / settings.long_model_dir
        return BaselineModelLabeler.from_directory(
            directory,
            model_name="long_window_24h",
            model_version=model_version_of(directory),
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
        labelers: LabelerResolver,
        coverage: CoveragePolicy,
        readings: ReadingSource,
        windows: WindowFeatures,
        features: FeatureRegistry,
        splitter: ChronologicalSplitter,
        checkpoints: CheckpointStore,
    ) -> None:
        self._labelers = labelers
        self._coverage = coverage
        self._readings = readings
        self._windows = windows
        self._features = features
        self._splitter = splitter
        self._checkpoints = checkpoints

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
        start = self._checkpoints.load(engine, horizon).last_window_end
        windows = self._load_windows(
            engine, horizon=horizon, active=active, start=start, end_time=end_time
        )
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
            start_window_end=start,
        )

    def persist(
        self,
        engine: Engine,
        batch: PreparedBatch,
        *,
        uri: str,
        content_hash: str,
    ) -> DatasetBuildResult:
        return self._persist_success(engine, batch, uri=uri, content_hash=content_hash)

    def _resolve_labeler(self, horizon: Horizon, labeler: Labeler | None) -> Labeler:
        return labeler or self._labelers.default_for(horizon)

    def _resolve_features(
        self,
        engine: Engine,
        *,
        active: Labeler,
        register_schema: bool,
    ) -> list[str]:
        feature_keys = self._features.resolve(
            engine,
            model_name=active.model_name,
            model_version=active.model_version,
            source_table=ProcessedReading.__tablename__,
            fallback_keys=list(active.keys),
        )
        if register_schema:
            self._features.register(
                engine,
                model_name=active.model_name,
                model_version=active.model_version,
                source_table=ProcessedReading.__tablename__,
                feature_keys=feature_keys,
            )
        return feature_keys

    def _load_windows(
        self,
        engine: Engine,
        *,
        horizon: Horizon,
        active: Labeler,
        start: datetime | None,
        end_time: datetime,
    ) -> list[WindowRow]:
        readings = self._readings.fetch(engine, start=start, end=end_time)
        windows = self._windows.build(
            horizon,
            readings,
            window_seconds=active.window_seconds,
            end_time=end_time,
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
        time_start = min(w.window_start for w in windows)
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
        artifact_id = self._checkpoints.commit_build(
            engine,
            batch,
            uri=uri,
            content_hash=content_hash,
            row_counts_split=row_counts_split,
            row_counts_class=row_counts_class,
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


def default_service() -> DatasetBuildService:
    """The production service: the one place its collaborators are built."""
    settings = get_settings()
    # the same preprocessing the models were trained and run with
    preprocessor = PreProcess(settings=settings.preprocess)
    decompose = Decompose()
    long_preprocess = LongPreProcess(
        preprocessor=preprocessor, decompose=decompose, settings=settings.long_window
    )
    return DatasetBuildService(
        labelers=LabelerResolver(),
        coverage=CoveragePolicy(),
        readings=ReadingSource(),
        windows=WindowFeatures(
            preprocessor,
            decompose,
            {
                "short": process_window,
                "long": partial(process_long_window, long_preprocess),
            },
        ),
        features=FeatureRegistry(),
        splitter=ChronologicalSplitter(),
        checkpoints=CheckpointStore(),
    )
