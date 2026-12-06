from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from guardian_layer.mlops.gate.exceptions import DatasetMismatchError, GateInputError
from guardian_layer.mlops.gate.pipeline.dataset import fetch_dataset

PAYLOAD = b"x"
GOOD_HASH = hashlib.sha256(PAYLOAD).hexdigest()
URI = "s3://datasets/short/2026-12-01.parquet"


class FakeS3:
    def __init__(self) -> None:
        self.downloads: list[tuple[str, str]] = []

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:  # noqa: N803
        self.downloads.append((Bucket, Key))
        Path(Filename).write_bytes(PAYLOAD)


def test_fetch_checks_hash(tmp_path: Path) -> None:
    s3 = FakeS3()
    with pytest.raises(DatasetMismatchError):
        fetch_dataset(s3, URI, "0" * 64, tmp_path)
    assert list(tmp_path.iterdir()) == []

    path = fetch_dataset(s3, URI, GOOD_HASH, tmp_path)
    assert path.read_bytes() == PAYLOAD
    assert s3.downloads[-1] == ("datasets", "short/2026-12-01.parquet")

    fetch_dataset(s3, URI, GOOD_HASH, tmp_path)
    assert len(s3.downloads) == 2  # the cached copy is reused


@pytest.mark.parametrize(
    "uri", ["https://x/y.parquet", "s3://bucket-only", "s3:///key"]
)
def test_fetch_rejects_non_s3_uri(tmp_path: Path, uri: str) -> None:
    with pytest.raises(GateInputError):
        fetch_dataset(FakeS3(), uri, GOOD_HASH, tmp_path)
