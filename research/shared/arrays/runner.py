"""The object runner (today's chunk pool) and the array runner (#169)."""

import logging
from typing import cast

import numpy as np
from joblib import Parallel, delayed

from guardian_layer.ai.datasets.windows import trusted_error
from guardian_layer.utils.schema import ChunkRows, WindowChunk
from research.shared.arrays.columns import sensor_columns, window_rows
from research.shared.arrays.exceptions import UntrustedChunk
from research.shared.arrays.interface import TableRunner
from research.shared.arrays.readings import reading_times
from research.shared.arrays.schema import ArrayRows, ArraySetup, SensorColumns
from research.shared.arrays.series import window_series
from research.shared.parallel import ChunkPool

logger = logging.getLogger(__name__)


def window_bounds(window: np.ndarray) -> list[tuple[int, int]]:
    """Each window's (start, stop) rows: the readings are sorted by slot, so a
    window is one run."""
    starts = np.concatenate(([0], np.flatnonzero(np.diff(window)) + 1))
    stops = np.append(starts[1:], len(window))
    return list(zip(starts.tolist(), stops.tolist(), strict=True))


def require_buildable(chunk: WindowChunk) -> None:
    """Refuse a chunk the arrays may not build: untrusted, or failing the trusted
    path's checks."""
    if not chunk.trusted:
        # the arrays skip the per-reading validator: only the read cache's are safe
        raise UntrustedChunk("the array runner builds trusted chunks only")
    error = trusted_error(chunk)
    if error is not None:
        raise ValueError(error)


def array_chunk_rows(chunk: WindowChunk, setup: ArraySetup) -> ArrayRows:
    """chunk_rows of a trusted chunk, from its arrays; module-level for loky."""
    require_buildable(chunk)
    times = reading_times(chunk.base, chunk.slot_seconds, chunk.slot)
    rows: list[list[float]] = []
    kept: list[int] = []
    columns: list[SensorColumns] = []
    bounds = window_bounds(chunk.window)
    for start, stop in bounds:
        series = window_series(chunk, slice(start, stop), times, chunk.preprocessor)
        window_columns = sensor_columns(series, chunk, setup)
        base_order = [sensor.sensor_id for sensor in series.base]
        for group, row in window_rows(
            window_columns, base_order, setup, chunk.preprocessor, chunk.feature_keys
        ):
            kept.append(group)
            rows.append(row)
        columns.extend(window_columns)
    logger.info("Built %d array windows, %d rows", len(bounds), len(rows))
    return ArrayRows(ChunkRows(rows, np.array(kept, dtype=np.int64)), columns)


class ObjectRunner(TableRunner):
    """Today's path: the chunk pool turns Sensor windows into rows."""

    def __init__(self, pool: ChunkPool) -> None:
        self.pool = pool

    def run(self, chunks: list[WindowChunk]) -> list[ChunkRows]:
        return self.pool.run(chunks)


class ArrayRunner(TableRunner):
    """The chunks' rows from their arrays in loky workers; keeps the per-sensor
    columns of its last run (the fault-free pass of the seed reuse)."""

    def __init__(self, setup: ArraySetup, workers: int) -> None:
        self.setup = setup
        self.workers = workers
        self.columns: list[SensorColumns] = []

    def run(self, chunks: list[WindowChunk]) -> list[ChunkRows]:
        # a Parallel per run, as ChunkPool.run; it returns a list here
        parallel = Parallel(n_jobs=self.workers, return_as="list")
        done = cast(
            list[ArrayRows],
            parallel(delayed(array_chunk_rows)(c, self.setup) for c in chunks),
        )
        self.columns = [column for part in done for column in part.columns]
        return [part.rows for part in done]
