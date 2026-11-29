from __future__ import annotations

import pytest

from guardian_layer.ai.dataset_builder.storage_upload import SupabaseS3Uploader


class _NotFound(Exception):
    def __init__(self) -> None:
        self.response = {"Error": {"Code": "404"}}


class _FakeClient:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentType: str
    ) -> None:
        self.objects[f"{Bucket}/{Key}"] = Body

    def head_object(self, *, Bucket: str, Key: str) -> None:
        if f"{Bucket}/{Key}" not in self.objects:
            raise _NotFound()


def test_s3_from_env_reads_supabase_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EndPoint", "https://example.supabase.co/storage/v1/s3")
    monkeypatch.setenv("KeyId", "abc")
    monkeypatch.setenv("SecretKey", "def")
    uploader = SupabaseS3Uploader.from_env("datasets")
    assert uploader.endpoint == "https://example.supabase.co/storage/v1/s3"
    assert uploader.key_id == "abc"
    assert uploader.secret_key == "def"


def test_s3_upload_and_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeClient()
    uploader = SupabaseS3Uploader(
        bucket="datasets",
        endpoint="https://example",
        key_id="id",
        secret_key="secret",
    )
    monkeypatch.setattr(uploader, "_client", lambda: fake)

    uri = uploader.upload(
        path="short/a.parquet", data=b"123", content_type="application/octet-stream"
    )
    assert uri == "s3://datasets/short/a.parquet"
    assert uploader.exists(path="short/a.parquet") is True


def test_s3_upload_rejects_overwrite(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = _FakeClient()
    fake.put_object(
        Bucket="datasets",
        Key="short/existing.parquet",
        Body=b"old",
        ContentType="application/octet-stream",
    )
    uploader = SupabaseS3Uploader(
        bucket="datasets",
        endpoint="https://example",
        key_id="id",
        secret_key="secret",
    )
    monkeypatch.setattr(uploader, "_client", lambda: fake)

    with pytest.raises(FileExistsError):
        uploader.upload(
            path="short/existing.parquet",
            data=b"new",
            content_type="application/octet-stream",
        )
