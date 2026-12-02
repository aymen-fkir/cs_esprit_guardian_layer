from __future__ import annotations

import pytest
from botocore.exceptions import ClientError

from guardian_layer.ai.dataset_builder.storage import S3ObjectVerifier, S3Uploader


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code}}, "HeadObject")


class _FakeClient:
    def __init__(self, head_error: str | None = None) -> None:
        self.objects: dict[str, bytes] = {}
        self.head_error = head_error

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentType: str
    ) -> object:
        self.objects[f"{Bucket}/{Key}"] = Body
        return {}

    def head_object(self, *, Bucket: str, Key: str) -> object:
        if self.head_error is not None:
            raise _client_error(self.head_error)
        if f"{Bucket}/{Key}" not in self.objects:
            raise _client_error("404")
        return {}


def test_s3_upload_and_exists() -> None:
    fake = _FakeClient()
    uploader = S3Uploader(fake, "datasets")
    verifier = S3ObjectVerifier(fake, "datasets")

    uri = uploader.upload(
        path="short/a.parquet", data=b"123", content_type="application/octet-stream"
    )
    assert uri == "s3://datasets/short/a.parquet"
    assert verifier.exists(path="short/a.parquet") is True


def test_s3_uri_without_upload() -> None:
    fake = _FakeClient()
    assert S3Uploader(fake, "datasets").uri("short/a.parquet") == (
        "s3://datasets/short/a.parquet"
    )
    assert fake.objects == {}


def test_s3_verifier_rejects_missing() -> None:
    verifier = S3ObjectVerifier(_FakeClient(), "datasets")
    assert verifier.exists(path="short/missing.parquet") is False


def test_s3_verifier_raises_on_other_errors() -> None:
    # a permission error must not be read as "the object is missing"
    verifier = S3ObjectVerifier(_FakeClient(head_error="403"), "datasets")
    with pytest.raises(ClientError):
        verifier.exists(path="short/a.parquet")
