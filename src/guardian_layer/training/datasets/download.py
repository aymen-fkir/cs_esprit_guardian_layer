"""Orchestrate latest-dataset discovery and caching."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse

from guardian_layer.training.datasets.cache import (
    DownloadedDataset,
    cache_root,
    cached_path,
    fetch_to_cache,
)
from guardian_layer.training.datasets.client import S3Client, create_s3_client
from guardian_layer.training.datasets.config import load_s3_settings
from guardian_layer.training.datasets.selection import (
    DATASET_BUCKET,
    DatasetObject,
    pick_latest,
)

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


def download_dataset_uri(
    root: Path, uri: str, *, client: S3Client | None = None
) -> DownloadedDataset:
    """Download an ``s3://bucket/key`` dataset URI into the local cache (#146)."""
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"Expected s3://bucket/key URI, got {uri!r}")
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    s3 = client if client is not None else create_s3_client(load_s3_settings(root))
    head = s3.head_object(Bucket=bucket, Key=key)
    last_modified = head["LastModified"]
    size = head["ContentLength"]
    if not isinstance(last_modified, datetime):
        raise TypeError(f"S3 object {key!r} has no valid LastModified value.")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError(f"S3 object {key!r} has an invalid size.")
    if last_modified.tzinfo is None:
        last_modified = last_modified.replace(tzinfo=UTC)
    selected = DatasetObject(key, last_modified, size)
    horizon = key.split("/", 1)[0] if "/" in key else "short"
    destination = cache_root() / horizon / Path(key).name
    # fetch_to_cache hard-codes DATASET_BUCKET; download directly when buckets differ
    if bucket == DATASET_BUCKET:
        fetch_to_cache(s3, selected, destination)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(Bucket=bucket, Key=key, Filename=str(destination))
    return DownloadedDataset(destination, uri, last_modified)
