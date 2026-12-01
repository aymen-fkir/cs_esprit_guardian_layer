"""Object presence checks, separate from upload adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod

from botocore.exceptions import ClientError

from guardian_layer.ai.dataset_builder.storage.upload import S3WriteClient

# codes S3-compatible stores use for "no such object"; anything else (403, 5xx) is
# a real failure and must not be read as "missing"
_MISSING_CODES = frozenset({"404", "NoSuchKey", "NotFound"})


class ObjectVerifier(ABC):
    """Tells whether an object is present (used to verify an upload)."""

    @abstractmethod
    def exists(self, *, path: str) -> bool:
        """True if the object at ``path`` is present."""


class MemoryObjectVerifier(ObjectVerifier):
    """In-memory presence checks for unit tests."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def exists(self, *, path: str) -> bool:
        return path in self.objects


class S3ObjectVerifier(ObjectVerifier):
    """Presence checks via S3 ``head_object``: one object, no listing limits."""

    def __init__(self, client: S3WriteClient, bucket: str) -> None:
        self._client = client
        self._bucket = bucket

    def exists(self, *, path: str) -> bool:
        try:
            self._client.head_object(Bucket=self._bucket, Key=path)
        except ClientError as exc:
            if str(exc.response.get("Error", {}).get("Code", "")) in _MISSING_CODES:
                return False
            raise
        return True
