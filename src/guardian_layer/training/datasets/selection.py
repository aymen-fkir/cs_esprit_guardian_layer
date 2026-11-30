"""Latest dataset-object selection."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from guardian_layer.training.datasets.client import S3Client

DATASET_BUCKET = "datasets"


@dataclass(frozen=True)
class DatasetObject:
    key: str
    last_modified: datetime
    size: int


def list_candidates(
    client: S3Client, horizon: str
) -> list[DatasetObject]:
    paginator = client.get_paginator("list_objects_v2")
    candidates: list[DatasetObject] = []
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
            candidates.append(DatasetObject(key, last_modified, size))
    return candidates


def pick_latest(client: S3Client, horizon: str) -> DatasetObject:
    candidates = list_candidates(client, horizon)
    prefix = f"{horizon}/"
    if not candidates:
        raise FileNotFoundError(
            f"No Parquet dataset was found in the {DATASET_BUCKET!r} bucket "
            f"under the {prefix!r} prefix."
        )
    return max(candidates, key=lambda item: (item.last_modified, item.key))
