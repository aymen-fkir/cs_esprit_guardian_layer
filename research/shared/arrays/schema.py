"""The array table build's types (#169)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from guardian_layer.ai.datasets.windows import LabelledWindows
from guardian_layer.utils.config import LongWindowSettings
from guardian_layer.utils.schema import (
    ChunkRows,
    FloatArray,
    SourceReadings,
    WindowGroups,
)
from research.shared.parallel import ChunkPool

if TYPE_CHECKING:  # interface.py reads this module's types
    from research.shared.arrays.interface import TableColumns


@dataclass(frozen=True, slots=True)
class SensorWindow:
    """One sensor's series in one window, as the object path sees it."""

    sensor: int  # index into the chunk's SensorTable
    group: int  # its sensor-window
    sensor_id: str
    cluster: str
    times: FloatArray  # sorted by time, ties by packet order
    raw: FloatArray
    counters: dict[str, float]  # {} in a long series
    value_range: tuple[float, float] | None  # None in a long series
    lat: float | None
    lon: float | None


@dataclass(frozen=True, slots=True)
class WindowSeries:
    """One window's sensors: ``base`` after finite + deduplicate (first surviving
    arrival order), ``long`` after finite + unique readings (first finite arrival
    order)."""

    base: list[SensorWindow]
    long: list[SensorWindow]


@dataclass(frozen=True, slots=True)
class SensorColumns:
    """One sensor-window's columns but the neighbour ones, and what those read."""

    group: int
    sensor_id: str
    cluster: str
    # its own columns as a float vector: a dict of floats costs ~4 KB a
    # sensor-window, and a source's clean columns stay in memory and on disk
    own_keys: tuple[str, ...]  # one tuple shared by the window's sensors
    own_values: FloatArray
    mean: float  # of the normalized values: the spatial deltas
    last: float
    slope: float  # the long slope: the neighbour slope delta (0 in a short table)
    lat: float | None
    lon: float | None


@dataclass(frozen=True, slots=True)
class ArrayRows:
    """A chunk's rows, and the per-sensor columns they came from (seed reuse)."""

    rows: ChunkRows
    columns: list[SensorColumns]


@dataclass(frozen=True, slots=True)
class RunnerInputs:
    """What any table runner may be built from."""

    pool: ChunkPool
    table: TableColumns  # the long or the short columns
    builder: LabelledWindows
    data: SourceReadings  # the source's readings, no fault injected
    feature_keys: tuple[str, ...]
    clean_path: Path  # where the seed reuse caches the fault-free columns
    require_eligible: bool = True
    groups: WindowGroups | None = None


@dataclass(frozen=True, slots=True)
class LongTableSpec:
    """One long table of a run: its injection seed and how it is built."""

    seed: int
    long_window: LongWindowSettings | None  # None: the shipped settings
    wide: bool


@dataclass(frozen=True, slots=True)
class TablePlan:
    """A long table ensure_long_tables still has to write: its spec, its cache
    path and the folder its source parts wait in."""

    spec: LongTableSpec
    path: Path
    parts: Path
