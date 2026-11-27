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
