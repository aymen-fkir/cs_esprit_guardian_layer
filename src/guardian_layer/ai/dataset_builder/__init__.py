"""Dataset builder (#140): labeled Parquet from ``transformed_windows``."""

from guardian_layer.ai.dataset_builder.builder import (
    DatasetBuildService,
    build_dataset,
)
from guardian_layer.ai.dataset_builder.errors import (
    InsufficientDataError,
    MissingFeaturesError,
)
from guardian_layer.ai.dataset_builder.factory import DatasetBuilderFactory
from guardian_layer.ai.dataset_builder.schema import DatasetBuildResult

__all__ = [
    "DatasetBuildResult",
    "DatasetBuildService",
    "DatasetBuilderFactory",
    "InsufficientDataError",
    "MissingFeaturesError",
    "build_dataset",
]
