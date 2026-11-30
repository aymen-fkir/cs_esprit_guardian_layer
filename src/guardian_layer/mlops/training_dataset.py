"""Backward-compatible dataset download API."""

from guardian_layer.training.datasets.cache import DownloadedDataset
from guardian_layer.training.datasets.download import download_latest_dataset

__all__ = ["DownloadedDataset", "download_latest_dataset"]
