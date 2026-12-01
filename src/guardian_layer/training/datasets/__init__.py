"""Dataset discovery and download utilities."""

from .download import download_latest_dataset
from .selection import DatasetObject

DownloadedDataset = __import__(
    "guardian_layer.training.datasets.cache", fromlist=["DownloadedDataset"]
).DownloadedDataset

__all__ = ["DownloadedDataset", "DatasetObject", "download_latest_dataset"]
