from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import TYPE_CHECKING, NamedTuple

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


class DatasetRow(NamedTuple):  # one parsed dataset value, before it becomes a reading
    timestamp: datetime
    station: str
    kind: str  # the measured quantity: metadata.type
    unit: str
    value: float
    lat: float | None = None
    lon: float | None = None
    label: Anomalies | None = None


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
    last_flush: datetime = field(default_factory=datetime.now)
    window_size: int = field(
        default=10
    )  # how many readings to keep in memory (10 sec of readings)
    high_watermark: int = field(default=20)  # when to flush to disk (every 20 sec)

    @property
    def length(self) -> int:
        return len(self.readings)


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
