from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING
from uuid import uuid4

from pydantic import BaseModel

if TYPE_CHECKING:
    from guardian_layer.managers.buffer_manger import BufferManager


class Status(StrEnum):
    SUCCESS = "success"
    FAILED = "failed"


class Component(StrEnum):
    CONSUMER = "consumer"
    CLUSTER = "cluster"
    BUFFER = "buffer"


class Anomalies(StrEnum):
    OUT_OF_RANGE = "out_of_range"
    SPOOFED_DATA = "spoofed_data"
    NOT_SENSOR_DATA = "not_sensor_data"
    SENSOR_MALFUNCTION = "sensor_malfunction"
    SENSOR_IS_DOWN = "sensor_is_down"


class CheckResult(StrEnum):  # a static check that names no anomaly, instead of None
    PASS = "pass"  # checked, nothing wrong
    NOT_CHECKED = "not_checked"  # could not check (no range, bad input): not "clean"


class Metadata(BaseModel):
    lat: float | None = None
    lon: float | None = None
    packet_order: int
    type: str
    upper_range: float | None = None
    lower_range: float | None = None


class Sensor(BaseModel):
    sensor_id: str
    cluster_id: str
    value: float
    unit: str
    timestamp: datetime
    metadata: Metadata | None = None


@dataclass(frozen=True, slots=True)
class LabeledReading:  # one loaded dataset reading and what the source says about it
    sensor: Sensor
    label: Anomalies | None = None  # from a source fault flag; None = no flag (normal)
    event: bool = False  # inside a real-world event window (NAB); not a fault


@dataclass(slots=True)
class Ack:  # renamed from Message to avoid clashing with the telemetry dict type
    id: str  # unique message id
    detail: str  # text note
    status: Status
    sender: Component
    receiver: Component

    @property
    def ok(self) -> bool:  # derived, cannot disagree with status
        return self.status is Status.SUCCESS


@dataclass(slots=True)
class Buffer:  # what workers receive
    id: str
    sensor_id: str
    readings: list[Sensor]
    last_update: datetime
    last_flush: datetime = field(default_factory=lambda: datetime.now(UTC))
    window_size: int = field(
        default=200
    )  # how many readings to keep in memory (200 elements)
    flush_size: int = field(default=100)  # how many oldest readings a flush takes
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )  # guards readings, last_flush and last_update

    @property
    def length(self) -> int:
        return len(self.readings)

    def add_reading(self, reading: Sensor) -> Buffer | None:
        """Append a reading, flushing the oldest ``flush_size`` first when full.

        Returns the flushed Buffer, or None when no flush ran.
        """
        flushed: list[Sensor] | None = None
        with self._lock:
            if len(self.readings) >= self.window_size:
                flushed = self.readings[: self.flush_size]
                del self.readings[: self.flush_size]
                self.last_flush = datetime.now(UTC)
            self.readings.append(reading)
            self.last_update = datetime.now(UTC)
            flushed_at = self.last_flush

        if flushed is None:
            return None

        try:
            return Buffer(
                id=str(uuid4()),
                sensor_id=self.sensor_id,
                readings=flushed,
                last_update=flushed_at,
                last_flush=flushed_at,
                window_size=self.window_size,
                flush_size=self.flush_size,
            )
        except BaseException:
            self.restore(flushed)  # the readings were already taken out: put them back
            raise

    def restore(self, readings: list[Sensor]) -> None:
        """Put the readings of a failed flush back at the front, oldest first."""
        with self._lock:
            self.readings[:0] = readings


@dataclass(slots=True)
class Cluster:
    id: str
    sensor_type: str
    buffers: dict[str, BufferManager] = field(
        default_factory=dict
    )  # keyed by sensor_id
    last_update: datetime | None = None

    @property
    def length(self) -> int:
        return len(self.buffers)


@dataclass(frozen=True)
class Verdict:  # what the anomaly model says about one sensor's window
    sensor_id: str
    score: float  # anomaly score, 1 - P(normal), 0-1
    label: Anomalies | None  # the anomaly the model names; None = normal

    @property
    def anomalous(self) -> bool:  # derived, cannot disagree with label
        return self.label is not None


@dataclass(frozen=True)
class SensorSummary:
    """What the spatial step needs from one sensor's normalized window."""

    sensor_id: str
    cluster: str
    lat: float | None
    lon: float | None
    mean: float
    last: float
