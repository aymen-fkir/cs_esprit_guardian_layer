"""Test doubles for the dataset builder: in-memory storage and a fixed labeler.

The basename is unique on purpose: pytest's default import mode puts this folder on
``sys.path``, so tests import it as ``dataset_builder_fakes``.
"""

from __future__ import annotations

from guardian_layer.ai.dataset_builder.pipeline.labeling import Labeler
from guardian_layer.ai.dataset_builder.schema import LabeledRow, WindowRow
from guardian_layer.ai.dataset_builder.storage import ObjectVerifier, Uploader


class MemoryUploader(Uploader):
    """Keeps uploaded bytes in a dict; ``fail_next`` makes the next upload raise."""

    def __init__(
        self,
        objects: dict[str, bytes] | None = None,
        *,
        fail_next: bool = False,
    ) -> None:
        self.objects = objects if objects is not None else {}
        self.fail_next = fail_next

    def uri(self, path: str) -> str:
        return f"memory://{path}"

    def upload(self, *, path: str, data: bytes, content_type: str) -> str:
        del content_type
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("upload failed")
        self.objects[path] = data
        return self.uri(path)


class MemoryObjectVerifier(ObjectVerifier):
    """Presence checks against a ``MemoryUploader``'s dict."""

    def __init__(self, objects: dict[str, bytes]) -> None:
        self.objects = objects

    def exists(self, *, path: str) -> bool:
        return path in self.objects


class StubLabeler(Labeler):
    """Deterministic labeler (no model files): odd window ids are anomalies."""

    def __init__(
        self,
        *,
        model_name: str = "stub",
        model_version: str = "stub-v1",
        keys: list[str] | None = None,
    ) -> None:
        super().__init__(model_name, model_version)
        self._keys = keys if keys is not None else ["f1", "f2", "sample_count"]

    @property
    def keys(self) -> list[str]:
        return self._keys

    def label(self, rows: list[WindowRow]) -> list[LabeledRow]:
        return [
            LabeledRow(
                window=row,
                score=0.9 if row.id % 2 == 1 else 0.1,
                label="sensor_malfunction" if row.id % 2 == 1 else "normal",
                model_name=self.model_name,
                model_version=self.model_version,
            )
            for row in rows
        ]
