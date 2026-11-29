"""Upload Parquet to Supabase Storage (injectable for tests) (#140)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Protocol


class Uploader(Protocol):
    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        """Upload bytes; return a URI string."""
        ...

    def exists(self, *, path: str) -> bool:
        """True if the object is present (used to verify upload)."""
        ...


@dataclass
class MemoryUploader:
    """In-memory uploader for unit tests."""

    objects: dict[str, bytes] = field(default_factory=dict)
    fail_next: bool = False

    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("upload failed")
        self.objects[path] = data
        return f"memory://{path}"

    def exists(self, *, path: str) -> bool:
        return path in self.objects


@dataclass
class SupabaseUploader:
    """Uploads to a Supabase Storage bucket via the official client."""

    bucket: str
    url: str
    key: str

    @classmethod
    def from_env(cls, bucket: str) -> SupabaseUploader:
        url = os.environ.get("SUPABASE_URL", "").rstrip("/")
        key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get(
            "SUPABASE_KEY", ""
        )
        if not url or not key:
            raise ValueError(
                "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY (or SUPABASE_KEY) "
                "are required for live uploads"
            )
        return cls(bucket=bucket, url=url, key=key)

    def _client(self):  # type: ignore[no-untyped-def]
        from supabase import create_client

        return create_client(self.url, self.key)

    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        client = self._client()
        client.storage.from_(self.bucket).upload(
            path,
            data,
            file_options={"content-type": content_type, "upsert": "false"},
        )
        return f"supabase://{self.bucket}/{path}"

    def exists(self, *, path: str) -> bool:
        client = self._client()
        directory, _, name = path.rpartition("/")
        entries = client.storage.from_(self.bucket).list(directory or "")
        return any(entry.get("name") == name for entry in entries)


@dataclass
class SupabaseS3Uploader:
    """Uploads to Supabase Storage through its S3-compatible endpoint."""

    bucket: str
    endpoint: str
    key_id: str
    secret_key: str
    region: str = "us-east-1"

    @classmethod
    def from_env(cls, bucket: str) -> "SupabaseS3Uploader":
        endpoint = (
            os.environ.get("SUPABASE_S3_ENDPOINT")
            or os.environ.get("S3_ENDPOINT")
            or os.environ.get("EndPoint")
            or ""
        ).rstrip("/")
        key_id = (
            os.environ.get("SUPABASE_S3_KEY_ID")
            or os.environ.get("AWS_ACCESS_KEY_ID")
            or os.environ.get("KeyId")
            or ""
        )
        secret_key = (
            os.environ.get("SUPABASE_S3_SECRET_KEY")
            or os.environ.get("AWS_SECRET_ACCESS_KEY")
            or os.environ.get("SecretKey")
            or ""
        )
        region = os.environ.get("SUPABASE_S3_REGION", "us-east-1")
        if not endpoint or not key_id or not secret_key:
            raise ValueError(
                "SUPABASE_S3_ENDPOINT, SUPABASE_S3_KEY_ID and SUPABASE_S3_SECRET_KEY "
                "(or S3_ENDPOINT/KeyId/SecretKey) are required for S3 uploads"
            )
        return cls(
            bucket=bucket,
            endpoint=endpoint,
            key_id=key_id,
            secret_key=secret_key,
            region=region,
        )

    def _client(self):  # type: ignore[no-untyped-def]
        try:
            import boto3
        except ModuleNotFoundError as exc:
            raise RuntimeError("boto3 is required for SupabaseS3Uploader") from exc
        return boto3.client(
            "s3",
            endpoint_url=self.endpoint,
            aws_access_key_id=self.key_id,
            aws_secret_access_key=self.secret_key,
            region_name=self.region,
        )

    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        if self.exists(path=path):
            raise FileExistsError(f"object already exists: s3://{self.bucket}/{path}")
        client = self._client()
        client.put_object(
            Bucket=self.bucket,
            Key=path,
            Body=data,
            ContentType=content_type,
        )
        return f"s3://{self.bucket}/{path}"

    def exists(self, *, path: str) -> bool:
        client = self._client()
        try:
            client.head_object(Bucket=self.bucket, Key=path)
            return True
        except Exception as exc:  # botocore ClientError in production, fakes in tests
            response = getattr(exc, "response", {})
            code = str(response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise
