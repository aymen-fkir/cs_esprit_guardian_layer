"""Download the candidate's dataset and check it is the one its run trained on."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.parse import urlparse

from guardian_layer.mlops.gate.exceptions import DatasetMismatchError, GateInputError
from guardian_layer.training.datasets.client import S3Client

_CHUNK = 1024 * 1024


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):  # read in chunks
            digest.update(chunk)
    return digest.hexdigest()


def _bucket_and_key(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    key = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or not parsed.netloc or not key:
        raise GateInputError(f"dataset_uri {uri!r} is not s3://<bucket>/<key>")
    return parsed.netloc, key


def fetch_dataset(
    s3: S3Client, uri: str, expected_sha256: str, cache_dir: Path
) -> Path:
    """Cached path of the dataset at `uri`, downloaded once and hash-checked."""
    bucket, key = _bucket_and_key(uri)
    path = cache_dir / f"{expected_sha256}.parquet"
    if path.is_file() and _sha256(path) == expected_sha256:
        return path
    cache_dir.mkdir(parents=True, exist_ok=True)
    s3.download_file(Bucket=bucket, Key=key, Filename=str(path))
    actual = _sha256(path)
    if actual != expected_sha256:
        path.unlink(missing_ok=True)
        raise DatasetMismatchError(
            f"{uri} has sha256 {actual}, the training run logged {expected_sha256}"
        )
    return path
