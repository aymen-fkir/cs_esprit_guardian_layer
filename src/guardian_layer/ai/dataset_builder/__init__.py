"""Dataset builder (#140): labeled Parquet from ``transformed_windows``."""

from guardian_layer.ai.dataset_builder.builder import (
    DatasetBuildResult,
    build_dataset,
)
from guardian_layer.ai.dataset_builder.errors import (
    InsufficientDataError,
    MissingFeaturesError,
)

__all__ = [
    "DatasetBuildResult",
    "InsufficientDataError",
    "MissingFeaturesError",
    "build_dataset",
]
