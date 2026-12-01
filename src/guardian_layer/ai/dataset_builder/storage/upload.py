"""Upload adapters for dataset artifacts (#140)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol


class S3WriteClient(Protocol):
    """The two S3 calls the builder needs; a boto3 client from main's
    ``training.datasets.create_s3_client`` satisfies it."""

    def put_object(
        self, *, Bucket: str, Key: str, Body: bytes, ContentType: str
    ) -> object: ...

    def head_object(self, *, Bucket: str, Key: str) -> object: ...


class Uploader(ABC):
    """Writes dataset bytes to storage and names where they live."""

    @abstractmethod
    def uri(self, path: str) -> str:
        """The URI of ``path``, whether or not it has been uploaded."""

    @abstractmethod
    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        """Upload bytes; return ``self.uri(path)``."""


class S3Uploader(Uploader):
    """Uploads to the Supabase Storage S3 endpoint through an injected client."""

    def __init__(self, client: S3WriteClient, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    def uri(self, path: str) -> str:
        return f"s3://{self._bucket}/{path}"

    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        self._client.put_object(
            Bucket=self._bucket, Key=path, Body=data, ContentType=content_type
        )
        return self.uri(path)
