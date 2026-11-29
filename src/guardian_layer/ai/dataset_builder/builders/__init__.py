"""Registered dataset builders. Importing this package registers them."""

from guardian_layer.ai.dataset_builder.builders.parquet import ParquetDatasetBuilder

__all__ = ["ParquetDatasetBuilder"]
