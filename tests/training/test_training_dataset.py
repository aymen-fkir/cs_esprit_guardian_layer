from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from guardian_layer.mlops.training_dataset import download_latest_dataset


class FakePaginator:
    def __init__(self, pages: list[Mapping[str, object]]) -> None:
        self.pages = pages
        self.request: dict[str, object] | None = None

    def paginate(self, **kwargs: object) -> Iterable[Mapping[str, object]]:
        self.request = kwargs
        return self.pages


class FakeS3Client:
    def __init__(
        self,
        pages: list[Mapping[str, object]],
        objects: dict[str, bytes],
    ) -> None:
        self.paginator = FakePaginator(pages)
        self.objects = objects
        self.downloads: list[tuple[str, str, str]] = []

    def get_paginator(self, operation_name: str) -> FakePaginator:
        assert operation_name == "list_objects_v2"
        return self.paginator

    def download_file(self, Bucket: str, Key: str, Filename: str) -> None:
        self.downloads.append((Bucket, Key, Filename))
        Path(Filename).write_bytes(self.objects[Key])


def s3_object(key: str, last_modified: datetime, size: int) -> dict[str, object]:
    return {"Key": key, "LastModified": last_modified, "Size": size}


def test_downloads_latest_parquet_for_requested_horizon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    older = b"old"
    latest = b"newest"
    start = datetime(2026, 1, 1, tzinfo=UTC)
    client = FakeS3Client(
        [
            {
                "Contents": [
                    s3_object("short/ffffffff_old.parquet", start, len(older)),
                    s3_object(
                        "long/ffffffff_newer.parquet",
                        start + timedelta(days=2),
                        20,
                    ),
                ]
            },
            {
                "Contents": [
                    s3_object(
                        "short/00000000_latest.parquet",
                        start + timedelta(days=1),
                        len(latest),
                    ),
                    s3_object(
                        "short/ignore.txt",
                        start + timedelta(days=3),
                        12,
                    ),
                    s3_object(
                        "other/ffffffff.parquet",
                        start + timedelta(days=4),
                        10,
                    ),
                ]
            },
        ],
        {
            "short/ffffffff_old.parquet": older,
            "short/00000000_latest.parquet": latest,
        },
    )
    cache = tmp_path / "cache"
    monkeypatch.setenv("GUARDIAN_TRAINING_DATASET_CACHE", str(cache))

    dataset = download_latest_dataset(tmp_path, "short", client=client)

    assert dataset.uri == "s3://datasets/short/00000000_latest.parquet"
    assert dataset.last_modified == start + timedelta(days=1)
    assert dataset.path.read_bytes() == latest
    assert client.paginator.request == {"Bucket": "datasets"}
    assert len(client.downloads) == 1
    assert client.downloads[0][:2] == ("datasets", "short/00000000_latest.parquet")


def test_missing_horizon_dataset_fails_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = FakeS3Client([{"Contents": []}], {})
    monkeypatch.setenv("GUARDIAN_TRAINING_DATASET_CACHE", str(tmp_path / "cache"))

    with pytest.raises(FileNotFoundError, match="long/"):
        download_latest_dataset(tmp_path, "long", client=client)


def test_unsupported_horizon_fails_before_listing(tmp_path: Path) -> None:
    client = FakeS3Client([], {})

    with pytest.raises(ValueError, match="Unsupported"):
        download_latest_dataset(tmp_path, "medium", client=client)

    assert client.paginator.request is None
