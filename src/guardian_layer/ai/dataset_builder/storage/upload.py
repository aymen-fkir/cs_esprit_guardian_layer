"""Upload adapters for dataset artifacts (injectable for tests) (#140)."""

from __future__ import annotations

from typing import Any, Protocol

from guardian_layer.ai.dataset_builder.storage.clients import (
    build_s3_client,
    build_supabase_client,
)
from guardian_layer.ai.dataset_builder.storage.settings import (
    SupabaseS3Settings,
    SupabaseStorageSettings,
)
from guardian_layer.ai.dataset_builder.storage.verify import (
    ObjectVerifier,
    S3ObjectVerifier,
    SupabaseObjectVerifier,
)


class Uploader(Protocol):
    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        """Upload bytes; return a URI string."""
        ...


class MemoryUploader:
    """In-memory uploader for unit tests."""

    def __init__(
        self,
        objects: dict[str, bytes] | None = None,
        *,
        fail_next: bool = False,
    ) -> None:
        self.objects = objects if objects is not None else {}
        self.fail_next = fail_next

    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        del content_type  # unused; kept for Uploader protocol parity
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("upload failed")
        self.objects[path] = data
        return f"memory://{path}"


class SupabaseUploader:
    """Uploads to a Supabase Storage bucket via an injected client."""

    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    @classmethod
    def from_settings(
        cls, settings: SupabaseStorageSettings | None = None
    ) -> tuple[SupabaseUploader, ObjectVerifier]:
        resolved = settings or SupabaseStorageSettings()  # type: ignore[call-arg]
        client = build_supabase_client(resolved)
        return cls(client, resolved.bucket), SupabaseObjectVerifier(
            client, resolved.bucket
        )

    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        self._client.storage.from_(self._bucket).upload(
            path,
            data,
            file_options={"content-type": content_type, "upsert": "false"},
        )
        return f"supabase://{self._bucket}/{path}"


class SupabaseS3Uploader:
    """Uploads to Supabase Storage through an injected S3 client."""

    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    @classmethod
    def from_settings(
        cls, settings: SupabaseS3Settings | None = None
    ) -> tuple[SupabaseS3Uploader, ObjectVerifier]:
        resolved = settings or SupabaseS3Settings()  # type: ignore[call-arg]
        client = build_s3_client(resolved)
        return cls(client, resolved.bucket), S3ObjectVerifier(client, resolved.bucket)

    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        self._client.put_object(
            Bucket=self._bucket,
            Key=path,
            Body=data,
            ContentType=content_type,
        )
        return f"s3://{self._bucket}/{path}"
