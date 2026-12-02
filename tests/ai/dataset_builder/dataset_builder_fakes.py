"""Test doubles for the dataset builder: in-memory storage and a fixed labeler.

The basename is unique on purpose: pytest's default import mode puts this folder on
``sys.path``, so tests import it as ``dataset_builder_fakes``.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from guardian_layer.ai.dataset_builder.pipeline.labeling import Labeler
from guardian_layer.ai.dataset_builder.schema import LabeledRow, WindowRow
from guardian_layer.ai.dataset_builder.storage import ObjectVerifier, Uploader
from guardian_layer.storage import ProcessedReading, RawReading

START = datetime(2026, 1, 1, tzinfo=UTC)


def seed_readings(
    engine: Engine,
    *,
    hours: float,
    start: datetime = START,
    sensors: int = 3,
    step_seconds: float = 60.0,
) -> datetime:
    """One reading per sensor every ``step_seconds`` for ``hours``; returns the end."""
    rows: list[tuple[RawReading, ProcessedReading]] = []
    for i in range(int(hours * 3600 / step_seconds)):
        at = start + timedelta(seconds=i * step_seconds)
        for s in range(sensors):
            value = 1.0 + s + 0.2 * math.sin(i / 7 + s)
            metadata = {
                "lat": 36.8,
                "lon": 10.2 + 0.001 * s,
                "packet_order": i + 1,
                "type": "water_level",
                "lower_range": 0.0,
                "upper_range": 5.0,
            }
            raw = RawReading(data={"sensor_id": f"s{s}", "value": value})
            rows.append(
                (
                    raw,
                    ProcessedReading(
                        sensor_id=f"s{s}",
                        cluster_id="water_level",
                        timestamp=at,
                        value=value,
                        unit="m",
                        sensor_metadata=metadata,
                    ),
                )
            )
    with Session(engine) as session:
        for raw, processed in rows:
            session.add(raw)
            session.flush()  # the processed row needs the raw id
            processed.raw_reading_id = raw.id
            session.add(processed)
        session.commit()
    return start + timedelta(hours=hours)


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
    """Deterministic labeler (no model files): every other window is an anomaly.

    Windows default to 30 minutes so tests build few of them.
    """

    def __init__(
        self,
        *,
        model_name: str = "stub",
        model_version: str = "stub-v1",
        keys: list[str] | None = None,
        window_seconds: float = 1800.0,
    ) -> None:
        super().__init__(model_name, model_version, window_seconds)
        self._keys = keys if keys is not None else ["mean", "sample_count"]

    @property
    def keys(self) -> list[str]:
        return self._keys

    def label(self, rows: list[WindowRow]) -> list[LabeledRow]:
        return [
            LabeledRow(
                window=row,
                score=0.9 if i % 2 else 0.1,
                label="sensor_malfunction" if i % 2 else "normal",
                model_name=self.model_name,
                model_version=self.model_version,
            )
            for i, row in enumerate(rows)
        ]
