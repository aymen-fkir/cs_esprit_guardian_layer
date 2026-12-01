"""Training dataset cache paths."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from guardian_layer.training.datasets.client import S3Client
from guardian_layer.training.datasets.selection import DATASET_BUCKET, DatasetObject


@dataclass(frozen=True)
class DownloadedDataset:
    path: Path
    uri: str
    last_modified: datetime


def cache_root() -> Path:
    return Path(
        os.environ.get(
            "GUARDIAN_TRAINING_DATASET_CACHE",
            Path.home() / ".cache" / "guardian_layer" / "datasets",
        )
    ).expanduser()


def cached_path(horizon: str, selected: DatasetObject) -> Path:
    destination_dir = cache_root() / horizon
    destination_dir.mkdir(parents=True, exist_ok=True)
    return destination_dir / Path(selected.key).name


def fetch_to_cache(
    client: S3Client, selected: DatasetObject, destination: Path
) -> None:
    if destination.is_file() and destination.stat().st_size == selected.size:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent,
        prefix=f"{destination.name}.",
        suffix=".part",
        delete=False,
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        uri = f"s3://{DATASET_BUCKET}/{selected.key}"
        client.download_file(
            Bucket=DATASET_BUCKET,
            Key=selected.key,
            Filename=str(temporary_path),
        )
        actual_size = temporary_path.stat().st_size
        if actual_size != selected.size:
            raise OSError(
                f"Downloaded {uri} has {actual_size} bytes; "
                f"S3 reported {selected.size}."
            )
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
