"""Object presence checks, separate from upload adapters."""

from __future__ import annotations

from typing import Any, Protocol


class ObjectVerifier(Protocol):
    def exists(self, *, path: str) -> bool:
        """True if the object is present (used to verify upload)."""
        ...


class MemoryObjectVerifier:
    """In-memory presence checks for unit tests."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def exists(self, *, path: str) -> bool:
        return path in self.objects


class SupabaseObjectVerifier:
    """Presence checks via the Supabase Storage API."""

    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    def exists(self, *, path: str) -> bool:
        directory, _, name = path.rpartition("/")
        entries = self._client.storage.from_(self._bucket).list(directory or "")
        return any(entry.get("name") == name for entry in entries)


class S3ObjectVerifier:
    """Presence checks via S3 head_object."""

    def __init__(self, client: Any, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    def exists(self, *, path: str) -> bool:
        try:
            self._client.head_object(Bucket=self._bucket, Key=path)
            return True
        except Exception as exc:  # botocore ClientError in production, fakes in tests
            response = getattr(exc, "response", {})
            code = str(response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound"}:
                return False
            raise
