from __future__ import annotations

import pytest
from pydantic import ValidationError

from guardian_layer.ai.dataset_builder.storage import (
    S3ObjectVerifier,
    SupabaseS3Settings,
    SupabaseS3Uploader,
)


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


def test_s3_settings_reads_supabase_names(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EndPoint", "https://example.supabase.co/storage/v1/s3")
    monkeypatch.setenv("KeyId", "abc")
    monkeypatch.setenv("SecretKey", "def")
    settings = SupabaseS3Settings(bucket="datasets")
    assert settings.endpoint == "https://example.supabase.co/storage/v1/s3"
    assert settings.key_id == "abc"
    assert settings.secret_key == "def"
    assert settings.bucket == "datasets"


def test_s3_settings_require_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SUPABASE_S3_ENDPOINT", raising=False)
    monkeypatch.delenv("S3_ENDPOINT", raising=False)
    monkeypatch.delenv("EndPoint", raising=False)
    monkeypatch.delenv("SUPABASE_S3_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("KeyId", raising=False)
    monkeypatch.delenv("SUPABASE_S3_SECRET_KEY", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("SecretKey", raising=False)
    with pytest.raises(ValidationError):
        SupabaseS3Settings()


def test_s3_upload_and_exists() -> None:
    fake = _FakeClient()
    uploader = SupabaseS3Uploader(fake, "datasets")
    verifier = S3ObjectVerifier(fake, "datasets")

    uri = uploader.upload(
        path="short/a.parquet", data=b"123", content_type="application/octet-stream"
    )
    assert uri == "s3://datasets/short/a.parquet"
    assert verifier.exists(path="short/a.parquet") is True


def test_s3_verifier_rejects_missing() -> None:
    fake = _FakeClient()
    verifier = S3ObjectVerifier(fake, "datasets")
    assert verifier.exists(path="short/missing.parquet") is False
