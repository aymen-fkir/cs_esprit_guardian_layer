"""Worker and chunk counts for the research notebooks' process pools, and the one
pool that builds every research table's window chunks (#134)."""

import os
from threading import Lock
from typing import cast

import numpy as np
import psutil
from joblib import Parallel, delayed
from joblib.externals.loky import get_reusable_executor

from guardian_layer.ai.datasets.windows import LabelledWindows, chunk_rows
from guardian_layer.utils.schema import ChunkRows, SourceReadings, WindowChunk
from research.shared.settings import get_research_settings


def worker_count(
    cores: int, available_gb: float, memory_per_worker_gb: float, override: int | None
) -> int:
    """Workers the machine can feed: bounded by cores and by free RAM, never below 1."""
    wanted = override or int(available_gb // memory_per_worker_gb)
    return max(1, min(cores, wanted))


def machine_workers() -> int:
    """worker_count for this machine and the configured settings."""
    settings = get_research_settings().parallel
    return worker_count(
        os.cpu_count() or 1,
        psutil.virtual_memory().available / 1024**3,
        settings.memory_per_worker_gb,
        settings.workers,
    )


def chunk_count(windows: int, workers: int, chunks_per_worker: int) -> int:
    """Chunks to cut the windows into: a few per worker, never more than windows."""
    return max(1, min(windows, workers * chunks_per_worker))


def window_count(builder: LabelledWindows, data: SourceReadings) -> int:
    """The windows builder.build cuts ``data`` into (the chunk count's input)."""
    window_slots = builder.slots_per_window(float(data.info.sample_seconds))
    return len(np.unique(data.readings.slot // window_slots))


class ChunkPool:
    """One loky pool that turns window chunks into rows: every research build's
    chunks run here, one build after another, so there is no nested pool. Its
    ``run`` is a ChunkRunner."""

    def __init__(self, workers: int) -> None:
        self.workers = workers

    def run(self, chunks: list[WindowChunk]) -> list[ChunkRows]:
        """chunk_rows of each chunk, in the chunks' order; a chunk's error re-raises."""
        # a Parallel per run: loky reuses its workers while the arguments match, and
        # a held one would break once another loky user (another n_jobs) replaced
        # the shared executor; Parallel returns a list here (its stubs say generator)
        parallel = Parallel(n_jobs=self.workers, return_as="list")
        return cast(list[ChunkRows], parallel(delayed(chunk_rows)(c) for c in chunks))

    def chunks_for(self, windows: int) -> int:
        """How many chunks to cut a build of ``windows`` windows into."""
        chunks_per_worker = get_research_settings().parallel.chunks_per_worker
        return chunk_count(windows, self.workers, chunks_per_worker)

    def close(self) -> None:
        """Stop loky's idle workers: the next pool's workers start fresh, reading the
        settings files as they are then."""
        get_reusable_executor().shutdown(wait=True, kill_workers=True)


_lock = Lock()
_pool: ChunkPool | None = None


def get_chunk_pool() -> ChunkPool:
    """The one pool, sized by machine_workers on first use; the lock makes the check
    and the create one step."""
    global _pool
    with _lock:
        if _pool is None:
            _pool = ChunkPool(machine_workers())
        return _pool


def reset_chunk_pool() -> None:
    """Shut the pool down (tests, or after changing the settings)."""
    global _pool
    with _lock:
        if _pool is not None:
            _pool.close()
        _pool = None
