"""Orchestrate latest-dataset discovery and caching."""

from __future__ import annotations

from pathlib import Path

from guardian_layer.training.datasets.cache import (
    DownloadedDataset,
    cached_path,
    fetch_to_cache,
)
from guardian_layer.training.datasets.client import S3Client, create_s3_client
from guardian_layer.training.datasets.config import load_s3_settings
from guardian_layer.training.datasets.selection import DATASET_BUCKET, pick_latest

HORIZONS = {"short", "long"}


def download_latest_dataset(
    root: Path, horizon: str, client: S3Client | None = None
) -> DownloadedDataset:
    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported training horizon {horizon!r}.")
    s3 = client if client is not None else create_s3_client(load_s3_settings(root))
    selected = pick_latest(s3, horizon)
    destination = cached_path(horizon, selected)
    fetch_to_cache(s3, selected, destination)
    return DownloadedDataset(
        destination,
        f"s3://{DATASET_BUCKET}/{selected.key}",
        selected.last_modified,
    )
