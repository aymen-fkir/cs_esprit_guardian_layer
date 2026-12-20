from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Self

import numpy as np
import numpy.typing as npt
import polars as pl
from pydantic import (
    BaseModel,
    ConfigDict,
    FiniteFloat,
    JsonValue,
    NonNegativeInt,
    PositiveInt,
)

from guardian_layer.models.sensor import Anomalies, Sensor

if TYPE_CHECKING:  # runtime imports would cycle: these modules import the models
    from guardian_layer.pipelines.decompose import Decompose
    from guardian_layer.pipelines.preprocess import PreProcess

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
StrArray = npt.NDArray[np.str_]

# the feature builder of one window: sensor_id -> feature key -> value. Not a `type`
# statement, as the Flink image runs Python 3.11; quoted, as the pipeline types are
# imported for type checking only
Process = Callable[
    ["PreProcess", "Decompose", str, list[Sensor]], dict[str, dict[str, float]]
]


class DatasetRow(NamedTuple):  # one parsed dataset value, before it becomes a reading
    timestamp: datetime
    station: str
    kind: str  # the measured quantity: metadata.type
    unit: str
    value: float
    lat: float | None = None
    lon: float | None = None
    label: Anomalies | None = None
    event: bool = False  # inside a real-world event window; not a fault


@dataclass(frozen=True, slots=True)
class LabeledReading:  # one loaded dataset reading and what the source says about it
    sensor: Sensor
    label: Anomalies | None = None  # from a source fault flag; None = no flag (normal)
    event: bool = False  # inside a real-world event window (NAB); not a fault


class _Flat:
    """Arrays by field name: the flat layout of the ``.npz`` read cache."""

    __slots__ = ()
    __dataclass_fields__: ClassVar[dict[str, Any]]  # set by @dataclass

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> Self:
        return cls(**{f.name: arrays[f.name] for f in fields(cls)})

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True, slots=True)
class ReadingColumns(_Flat):
    """Per reading, sorted by (slot, station in natural order, time, loader order)."""

    slot: IntArray  # rescaled time: n-th sample period since the first reading
    value: FloatArray
    packet_order: IntArray
    lat: FloatArray  # NaN = none
    lon: FloatArray
    label: npt.NDArray[np.int8]  # index into ReadInfo.label_names, -1 = no source label
    event: BoolArray
    sensor: IntArray  # index into the SensorTable arrays


@dataclass(frozen=True, slots=True)
class SensorTable(_Flat):
    """Per sensor, in (station, type) order: the sensor index is its target rank."""

    sensor_id: StrArray
    cluster_id: StrArray
    unit: StrArray
    sensor_type: StrArray
    station: StrArray
    lower_range: FloatArray  # NaN = none
    upper_range: FloatArray


@dataclass(frozen=True, slots=True)
class ReadInfo(_Flat):
    """How the source was read, for a cache to compare with settings (0-d arrays)."""

    source: StrArray
    start: FloatArray  # epoch seconds of the first kept reading
    sample_seconds: FloatArray
    every_hours: IntArray
    block_hours: IntArray
    label_names: StrArray  # 1-d: the Anomalies values the label column indexes


@dataclass(frozen=True, slots=True)
class RawReadings:
    """What a loader's stream gives, before sampling drops and ranking.

    Per reading in loader order, and per sensor in first-seen order (the ``sensor``
    column indexes the per-sensor arrays).
    """

    time: FloatArray  # epoch seconds
    value: FloatArray
    lat: FloatArray  # NaN = none
    lon: FloatArray
    sensor: IntArray
    packet_order: IntArray
    label: npt.NDArray[np.int8]  # index into the Anomalies values, -1 = none
    event: BoolArray
    sensor_id: StrArray
    cluster_id: StrArray
    unit: StrArray
    sensor_type: StrArray
    lower_range: FloatArray  # NaN = none
    upper_range: FloatArray


@dataclass(frozen=True, slots=True)
class WindowGroups:
    """The sensor-windows of one source: the rows of each (window, sensor), in time
    order, and what each one is.

    ``window`` is per reading; the rest is per sensor-window, in target order (the
    sensor index is the target rank).
    """

    window_slots: int  # slots per window, the one place build reads it
    window: IntArray  # the window of each reading
    groups: list[IntArray]  # the rows of each sensor-window
    group_window: IntArray
    group_sensor: IntArray
    group_type: StrArray
    real: BoolArray  # the source labels a reading of it
    event: BoolArray  # inside an event window, and not real
    clean: BoolArray  # neither real nor event
    eligible: BoolArray  # clean, with enough readings to take features from


@dataclass(frozen=True, slots=True)
class TimeCuts:
    """Per sensor-window, the sides of the two time cuts."""

    train: BoolArray
    late: BoolArray  # the last training windows, which validate


@dataclass(frozen=True, slots=True)
class TrainingStats:
    """What the clean training windows say about normal values."""

    spreads: dict[str, float]  # per type, the median within-window std
    ranges: dict[str, tuple[float, float]]  # per type
    # per sensor, the spread faults are sized with (its own, or its type's when it
    # has too few windows; at least one step) and its smallest change of value
    sensor_spread: FloatArray
    sensor_step: FloatArray
    own_spread: BoolArray  # the sensor's spread is its own
    # the spread its jumps are screened with: 0, no test, when the type has none
    screen_spread: FloatArray


@dataclass(frozen=True, slots=True)
class SensorScale:
    """What a sensor's faults are sized with (#186)."""

    spread: float  # its normal within-window std
    value_range: tuple[float, float]  # its type's
    step: float = 0.0  # its smallest change of value, 0 = none known


@dataclass(frozen=True, slots=True)
class FaultTargets:
    """The sensor-windows faults may be injected into, in target order (#186)."""

    source: str
    rows: list[IntArray]  # each one's readings, in time order
    # the target right after it that a fault may go on into, -1 for none
    following: IntArray
    train: BoolArray  # training and test targets each get their share of faults
    spread: FloatArray  # its sensor's normal within-window std, at least one step
    step: FloatArray  # its sensor's smallest change of value, 0 = none known
    ranges: list[tuple[float, float]]  # its type's range
    seconds: FloatArray  # the time of each reading of the source, not per target
    window_seconds: float
    slot_seconds: float = 1.0  # seconds between consecutive slots

    def scale(self, target: int) -> SensorScale:
        return SensorScale(
            float(self.spread[target]), self.ranges[target], float(self.step[target])
        )


@dataclass(frozen=True, slots=True)
class InjectedFaults:
    values: FloatArray  # every reading of the source, faulted
    kinds: list[str]  # per target, "" = no visible fault
    excluded: BoolArray  # per target, it holds a fault nobody can see


@dataclass(frozen=True, slots=True)
class InjectionRun:
    """One source's injection: what is faulted so far, where faults may go and the
    random draws."""

    faults: InjectedFaults
    targets: FaultTargets
    rng: np.random.Generator


@dataclass(frozen=True, slots=True)
class WindowChunk:
    """Whole consecutive windows of one source, with what a worker needs to turn
    them into feature rows: only this chunk's readings, never the whole source.

    The per-reading arrays are the chunk's rows of the sorted readings.
    """

    slot: IntArray
    values: FloatArray  # faulted
    packet_order: IntArray
    lat: FloatArray  # NaN = none
    lon: FloatArray
    sensor: IntArray  # index into ``sensors``
    window: IntArray  # the window of each reading
    group: IntArray  # the sensor-window of each reading
    sensors: SensorTable
    base: datetime  # the time of slot 0
    slot_seconds: float
    process: Process
    preprocessor: PreProcess
    decompose: Decompose
    method: str
    feature_keys: tuple[str, ...]
    trusted: bool = False  # from the validated read cache: skip the validator


@dataclass(frozen=True, slots=True)
class ChunkRows:
    """One chunk's feature rows, and the sensor-window of each row."""

    rows: list[list[float]]
    kept: IntArray


@dataclass(frozen=True, slots=True)
class SensorSeries:
    """One sensor's part of a window, deduplicated: what process_window and the
    research columns read, built once per window."""

    readings: list[Sensor]  # arrival order
    cluster: str
    peers: list[Sensor]  # the cluster's readings in this window, arrival order
    times: FloatArray  # sorted by time, ties in sending order
    raw: FloatArray
    cleaned: FloatArray  # raw with the preprocessor's noise cleaning
    counters: dict[str, float]  # the deduplication counters


@dataclass(frozen=True, slots=True)
class SourceReadings:
    """One source's readings as numpy columns, ready to cut into windows.

    Only numpy arrays (scalars as 0-d arrays), so ``np.savez(path, **to_arrays())``
    caches it and ``from_arrays(np.load(path))`` reads it back: read once, build per
    seed. Each part loads alone, for the code that needs only its columns.
    """

    readings: ReadingColumns
    sensors: SensorTable
    info: ReadInfo

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> SourceReadings:
        return cls(
            ReadingColumns.from_arrays(arrays),
            SensorTable.from_arrays(arrays),
            ReadInfo.from_arrays(arrays),
        )

    def to_arrays(self) -> dict[str, np.ndarray]:
        return {
            **self.readings.to_arrays(),
            **self.sensors.to_arrays(),
            **self.info.to_arrays(),
        }


@dataclass(frozen=True)
class WindowDataset:
    """One row per sensor-window (one sensor in one window)."""

    features: FloatArray  # columns: feature_keys(method), or the keys asked for
    label: BoolArray  # injected with one of the asked kinds
    kind: StrArray  # "", an injected kind, "real_fault" or "event"
    sensor_type: StrArray
    real_fault: BoolArray  # the source labels a reading of it (kept apart)
    event: BoolArray  # inside a real-world event window, not a fault (kept apart)
    source_label: StrArray  # the source's Anomalies value, or ""
    train: BoolArray
    late: BoolArray  # the last training windows, which validate
    out_of_range: BoolArray  # injected, with a value outside its type's range
    sensor_id: StrArray
    window: IntArray  # window number: consecutive windows differ by 1
    dataset: StrArray  # the source name
    spreads: dict[str, float]  # per type, the spread faults were sized with


# which clean sensor-windows hold a fault of their own, from the source's readings, its
# sensor-windows and each sensor's normal spread (#186)
Screen = Callable[[SourceReadings, WindowGroups, FloatArray], BoolArray]


# the columns of one source's Parquet file (#158), in file order: collect's columns,
# with the per-sensor ones repeated on every row (dictionary encoding keeps them
# cheap). Plain strings, not Categorical: Parquet dictionary-encodes them anyway.
PARQUET_SCHEMA: dict[str, type[pl.DataType]] = {
    "timestamp": pl.Float64,  # epoch seconds UTC
    "value": pl.Float64,
    "sensor_id": pl.String,
    "cluster_id": pl.String,
    "unit": pl.String,
    "type": pl.String,
    "lower_range": pl.Float64,  # null = none
    "upper_range": pl.Float64,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "packet_order": pl.Int64,
    "label": pl.String,  # the Anomalies value, null = none
    "event": pl.Boolean,
}


@dataclass(frozen=True, slots=True)
class BlockBounds:
    """UTC epoch range ``[t_start, t_end)`` of one sampled Parquet block."""

    block_id: int
    t_start: float
    t_end: float


@dataclass(frozen=True, slots=True)
class SensorGapStats:
    """Running gap statistics for one sensor across streamed Parquet blocks (#186)."""

    below: int
    total: int
    max_below: float
    min_at_or_above: float
    last_time: float


@dataclass(frozen=True, slots=True)
class StreamPlan:
    """Global pass-1 summary used to stream and assemble one source by blocks (#186)."""

    source: str
    parts: Path
    period: float
    every_hours: int
    window_slots: int
    global_start: float
    sensors: SensorTable
    sensor_rank: dict[str, int]
    fast_sensors: frozenset[str]
    blocks: tuple[BlockBounds, ...]
    non_empty_blocks: tuple[BlockBounds, ...]
    train_split: float
    late_split: float | None
    screen_spread: FloatArray
    stats: TrainingStats
    train_dirty: dict[int, BoolArray]
    packet_offsets: dict[int, dict[str, int]]


@dataclass(frozen=True, slots=True)
class SensorMeta:
    """First-seen sensor metadata accumulated across streamed blocks (#186)."""

    cluster_id: str
    unit: str
    sensor_type: str
    lower_range: float
    upper_range: float


@dataclass(frozen=True, slots=True)
class StatsAccumulator:
    """Streaming accumulator for within-window training statistics (#186)."""

    seen_types: dict[str, None]
    type_varied: dict[str, list[float]]
    sensor_varied: dict[int, list[float]]
    type_min: dict[str, float]
    type_max: dict[str, float]
    abs_max: FloatArray
    step_buckets: list[dict[int, tuple[float, float]]]
    exact_step: FloatArray


@dataclass(frozen=True, slots=True)
class MetadataPassResult:
    """Outputs of Pass 1a-i before cut scanning (#186)."""

    source: str
    period: float
    every_hours: int
    window_slots: int
    global_start: float
    sensors: SensorTable
    sensor_rank: dict[str, int]
    fast_sensors: frozenset[str]
    blocks: tuple[BlockBounds, ...]
    packet_offsets: dict[int, dict[str, int]]


@dataclass(frozen=True, slots=True)
class CutsPassResult:
    """Outputs of Pass 1a-ii before Pass 1b training stats (#186)."""

    non_empty_blocks: tuple[BlockBounds, ...]
    train_blocks: tuple[BlockBounds, ...]
    train_split: float
    late_split: float | None


@dataclass(frozen=True, slots=True)
class PreparedBlock:
    """One block's readings, groups, time cuts, and QARTOD dirty flags (#186)."""

    block: BlockBounds
    data: SourceReadings
    groups: WindowGroups
    cuts: TimeCuts
    dirty: BoolArray


class SourceEntry(BaseModel):
    """One source of a Parquet copy: what it holds and how it was made."""

    model_config = ConfigDict(extra="forbid")

    rows: NonNegativeInt
    sensors: NonNegativeInt
    start: FiniteFloat  # epoch seconds of the first and last reading
    end: FiniteFloat
    bytes: NonNegativeInt  # the source's Parquet files on disk
    # the loader's own settings at export: a later change makes the copy stale
    loader: dict[str, JsonValue]
    # (every_hours, block_hours) pairs the copy was cut to; empty = every reading
    cuts: list[tuple[PositiveInt, PositiveInt]] = []


class ParquetManifest(BaseModel):
    """manifest.json of a Parquet copy, by source name."""

    model_config = ConfigDict(extra="forbid")

    sources: dict[str, SourceEntry] = {}
