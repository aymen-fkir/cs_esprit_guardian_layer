"""Part 1b (#169): each source's fault-free windows built once, then every seed
rebuilds only the sensor-windows its injection changed.

Injection changes values only: the slots, packet orders and sensors stay, so every
window keeps its series order, and a sensor-window whose values are bit-identical
gives the same columns. The neighbour columns read the whole window: they are built
again for every window from the merged columns.
"""

from typing import cast

import numpy as np
from joblib import delayed

from guardian_layer.ai.datasets.windows import LabelledWindows, process_window
from guardian_layer.utils.schema import (
    ChunkRows,
    FloatArray,
    SourceReadings,
    WindowChunk,
    WindowGroups,
)
from research.shared.arrays.interface import TableColumns, TableRunner
from research.shared.arrays.runner import ArrayRunner, require_buildable, window_bounds
from research.shared.arrays.schema import RunnerInputs, SensorColumns, WindowSeries
from research.shared.cache import load_pickle, save_pickle
from research.shared.parallel import run_chunk_calls


def clean_columns(
    builder: LabelledWindows,
    data: SourceReadings,
    runner: ArrayRunner,
    chunks: int,
    feature_keys: tuple[str, ...],
    require_eligible: bool = True,
    groups: WindowGroups | None = None,
) -> dict[int, SensorColumns]:
    """Every sensor-window's columns with no fault injected, by group."""
    if groups is None:
        groups = builder.window_groups(
            data, builder.min_samples, require_eligible=require_eligible
        )
    # process is the object path's: the array runner does not call it
    builder.window_features(
        data,
        groups,
        data.readings.value,
        process_window,
        feature_keys,
        chunks,
        runner.run,
        trusted=True,
    )
    return {column.group: column for column in runner.columns}


def cached_clean_columns(inputs: RunnerInputs) -> dict[int, SensorColumns]:
    """The source's fault-free columns: read from ``inputs.clean_path``, else built
    and written there (one file per source and settings, shared by every seed)."""
    if inputs.clean_path.exists():
        # the file holds the columns by group: written by this function only
        return cast(dict[int, SensorColumns], load_pickle(inputs.clean_path))
    clean = clean_columns(
        inputs.builder,
        inputs.data,
        ArrayRunner(inputs.table, inputs.pool.workers),
        inputs.pool.chunks,
        inputs.feature_keys,
        require_eligible=inputs.require_eligible,
        groups=inputs.groups,
    )
    inputs.clean_path.parent.mkdir(parents=True, exist_ok=True)
    save_pickle(clean, inputs.clean_path)  # an interrupted write is not cached
    return clean


def window_starts(builder: LabelledWindows, data: SourceReadings) -> dict[int, int]:
    """Each existing window's first reading index in ``data`` (readings sorted by
    slot); keyed by window number, so sparse gaps allocate no empty entries."""
    window_slots = builder.slots_per_window(float(data.info.sample_seconds))
    window = data.readings.slot // window_slots
    if not len(window):
        return {}
    starts = np.concatenate(([0], np.flatnonzero(np.diff(window)) + 1))
    return dict(zip(window[starts].tolist(), starts.tolist(), strict=True))


def changed_columns(
    series: WindowSeries,
    chunk: WindowChunk,
    table: TableColumns,
    changed: frozenset[int],
) -> dict[int, SensorColumns]:
    """The columns of the window's changed sensor-windows, by group."""
    if not any(sensor.group in changed for sensor in table.row_sensors(series)):
        return {}
    picked = WindowSeries(
        base=[sensor for sensor in series.base if sensor.group in changed],
        long=[sensor for sensor in series.long if sensor.group in changed],
    )
    return {column.group: column for column in table.sensor_columns(picked, chunk)}


def reuse_chunk_rows(
    chunk: WindowChunk,
    table: TableColumns,
    clean: dict[int, SensorColumns],
    changed: frozenset[int],
) -> ChunkRows:
    """The chunk's rows: the changed sensor-windows built, the others taken from
    ``clean``; module-level for loky."""
    require_buildable(chunk)
    times = table.times(chunk)
    rows: list[list[float]] = []
    kept: list[int] = []
    for start, stop in window_bounds(chunk.window):
        series = table.series(chunk, slice(start, stop), times)
        fresh = changed_columns(series, chunk, table, changed)
        columns = [
            fresh[sensor.group] if sensor.group in fresh else clean[sensor.group]
            for sensor in table.row_sensors(series)
        ]
        for group, row in table.window_rows(columns, series, chunk):
            kept.append(group)
            rows.append(row)
    return ChunkRows(rows, np.array(kept, dtype=np.int64))


class ReuseRunner(TableRunner):
    """A seed's chunks from the source's fault-free columns: only the sensor-windows
    whose values injection changed are built again."""

    def __init__(
        self,
        table: TableColumns,
        workers: int,
        clean: dict[int, SensorColumns],
        clean_values: FloatArray,
        window_start: dict[int, int],
    ) -> None:
        self.table = table
        self.workers = workers
        self.clean = clean
        self.clean_values = clean_values
        self.window_start = window_start

    def changed(self, chunk: WindowChunk) -> frozenset[int]:
        """The chunk's groups with any value not bit-identical to the clean one."""
        start = self.window_start[int(chunk.window[0])]
        clean = self.clean_values[start : start + len(chunk.values)]
        differs = chunk.values.view(np.int64) != clean.view(np.int64)
        return frozenset(np.unique(chunk.group[differs]).tolist())

    def run(self, chunks: list[WindowChunk]) -> list[ChunkRows]:
        work = []
        for chunk in chunks:
            # each worker gets only its chunk's share of the clean columns
            part = {g: self.clean[g] for g in np.unique(chunk.group).tolist()}
            work.append(
                delayed(reuse_chunk_rows)(chunk, self.table, part, self.changed(chunk))
            )
        return cast(list[ChunkRows], run_chunk_calls(work, self.workers))
