"""Dataset builder (#140): labeled Parquet from ``transformed_windows``."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Engine

from guardian_layer.ai.dataset_builder.errors import (
    InsufficientDataError,
    MissingFeaturesError,
)
from guardian_layer.ai.dataset_builder.factory import DatasetBuilderFactory
from guardian_layer.ai.dataset_builder.pipeline.labeling import Labeler
from guardian_layer.ai.dataset_builder.pipeline.service import (
    DatasetBuildService,
    default_service,
)
from guardian_layer.ai.dataset_builder.schema import DatasetBuildResult, Horizon
from guardian_layer.ai.dataset_builder.storage.upload import Uploader
from guardian_layer.ai.dataset_builder.storage.verify import ObjectVerifier
from guardian_layer.utils.config import get_settings


def build_dataset(
    horizon: Horizon,
    end_time: datetime,
    *,
    engine: Engine,
    uploader: Uploader,
    verifier: ObjectVerifier,
    labeler: Labeler | None = None,
    register_schema: bool = True,
    builder_name: str | None = None,
) -> DatasetBuildResult:
    """Compatibility entrypoint routed through the builder registry."""
    settings = get_settings().dataset_builder
    selected = builder_name or settings.builder_name
    builder = DatasetBuilderFactory(default_service()).create(selected)
    return builder.build(
        horizon,
        end_time,
        engine=engine,
        uploader=uploader,
        verifier=verifier,
        labeler=labeler,
        register_schema=register_schema,
    )


__all__ = [
    "DatasetBuildResult",
    "DatasetBuildService",
    "DatasetBuilderFactory",
    "Horizon",
    "InsufficientDataError",
    "MissingFeaturesError",
    "build_dataset",
]
