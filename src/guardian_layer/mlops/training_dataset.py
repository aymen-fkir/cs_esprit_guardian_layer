"""Discover and download the latest versioned training dataset from Supabase."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol, cast

import boto3

DATASET_BUCKET = "datasets"
HORIZONS = {"short", "long"}


class _Paginator(Protocol):
    def paginate(self, **kwargs: object) -> Iterable[Mapping[str, object]]: ...


class _S3Client(Protocol):
    def get_paginator(self, operation_name: str) -> _Paginator: ...

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None: ...


@dataclass(frozen=True)
class DownloadedDataset:
    path: Path
    uri: str
    last_modified: datetime


@dataclass(frozen=True)
class _DatasetObject:
    key: str
    last_modified: datetime
    size: int


def _read_environment_value(root: Path, names: tuple[str, ...]) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value and value.strip():
            return value.strip()

    env_file = root / ".env"
    if not env_file.is_file():
        return None

    values: dict[str, str] = {}
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        values[key.strip()] = value.strip().strip("\"'")
    return next((values[name] for name in names if values.get(name)), None)


def _read_secret(root: Path, filename: str) -> str:
    path = root / "secrets" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Required Supabase S3 secret file is missing: {path}")
    value = path.read_text(encoding="utf-8-sig").strip()
    if not value:
        raise ValueError(f"Required Supabase S3 secret file is empty: {path}")
    return value


def _create_s3_client(root: Path) -> _S3Client:
    endpoint = _read_environment_value(
        root, ("SUPABASE_S3_ENDPOINT", "MLFLOW_S3_ENDPOINT_URL")
    )
    region = _read_environment_value(root, ("SUPABASE_S3_REGION", "MLFLOW_S3_REGION"))
    if not endpoint:
        raise ValueError(
            "Set SUPABASE_S3_ENDPOINT or MLFLOW_S3_ENDPOINT_URL in the "
            "environment or repository .env file."
        )
    if not region:
        raise ValueError(
            "Set SUPABASE_S3_REGION or MLFLOW_S3_REGION in the "
            "environment or repository .env file."
        )

    return cast(
        _S3Client,
        boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=_read_secret(root, "s3_access_key.txt"),
            aws_secret_access_key=_read_secret(root, "s3_secret_key.txt"),
            region_name=region,
        ),
    )


def _latest_dataset_object(client: _S3Client, horizon: str) -> _DatasetObject:
    paginator = client.get_paginator("list_objects_v2")
    candidates: list[_DatasetObject] = []
    prefix = f"{horizon}/"

    for page in paginator.paginate(Bucket=DATASET_BUCKET):
        contents = page.get("Contents", [])
        if not isinstance(contents, list):
            raise TypeError("S3 list response has an invalid Contents value.")
        for item in contents:
            if not isinstance(item, Mapping):
                raise TypeError("S3 list response contains an invalid object.")
            key = item.get("Key")
            if not isinstance(key, str):
                continue
            if not key.startswith(prefix) or not key.lower().endswith(".parquet"):
                continue

            last_modified = item.get("LastModified")
            size = item.get("Size")
            if not isinstance(last_modified, datetime):
                raise ValueError(f"S3 object {key!r} has no valid LastModified value.")
            if last_modified.tzinfo is None or last_modified.utcoffset() is None:
                raise ValueError(
                    f"S3 object {key!r} has a timezone-naive LastModified."
                )
            if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
                raise ValueError(f"S3 object {key!r} has an invalid size.")
            candidates.append(_DatasetObject(key, last_modified, size))

    if not candidates:
        raise FileNotFoundError(
            f"No Parquet dataset was found in the {DATASET_BUCKET!r} bucket "
            f"under the {prefix!r} prefix."
        )
    return max(candidates, key=lambda item: (item.last_modified, item.key))


def download_latest_dataset(
    root: Path, horizon: str, client: _S3Client | None = None
) -> DownloadedDataset:
    """Download the most recently uploaded Parquet for one horizon.

    The S3 bucket is listed across all prefixes, then candidates are restricted
    to the horizon-specific object prefix proposed by dataset builder #140.
    """
    if horizon not in HORIZONS:
        raise ValueError(f"Unsupported training horizon {horizon!r}.")

    s3 = client if client is not None else _create_s3_client(root)
    selected = _latest_dataset_object(s3, horizon)
    uri = f"s3://{DATASET_BUCKET}/{selected.key}"
    cache_root = Path(
        os.environ.get(
            "GUARDIAN_TRAINING_DATASET_CACHE",
            Path.home() / ".cache" / "guardian_layer" / "datasets",
        )
    ).expanduser()
    destination_dir = cache_root / horizon
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / Path(selected.key).name

    if not destination.is_file() or destination.stat().st_size != selected.size:
        with tempfile.NamedTemporaryFile(
            dir=destination_dir,
            prefix=f"{destination.name}.",
            suffix=".part",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        try:
            s3.download_file(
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

    return DownloadedDataset(destination, uri, selected.last_modified)
