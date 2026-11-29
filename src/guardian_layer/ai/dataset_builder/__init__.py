"""Dataset builder (#140): labeled Parquet from ``transformed_windows``."""

from guardian_layer.ai.dataset_builder.builder import (
    DatasetBuildResult,
    DatasetBuildService,
    build_dataset,
)
from guardian_layer.ai.dataset_builder.errors import (
    InsufficientDataError,
    MissingFeaturesError,
)
from guardian_layer.ai.dataset_builder.factory import DatasetBuilderFactory

__all__ = [
    "DatasetBuildResult",
    "DatasetBuildService",
    "DatasetBuilderFactory",
    "InsufficientDataError",
    "MissingFeaturesError",
    "build_dataset",
]
