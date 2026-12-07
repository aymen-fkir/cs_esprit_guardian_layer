"""Backward-compatible dataset download API."""

from guardian_layer.training.datasets.cache import DownloadedDataset
from guardian_layer.training.datasets.download import (
    download_dataset_uri,
    download_latest_dataset,
)

__all__ = ["DownloadedDataset", "download_dataset_uri", "download_latest_dataset"]
