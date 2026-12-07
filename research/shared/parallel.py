"""Worker and chunk counts for the research notebooks' process pools, and the pool
that builds each research table's window chunks, sized per build (#134)."""

import logging
import os
from dataclasses import dataclass
from typing import cast

import numpy as np
import psutil
from joblib import Parallel, cpu_count, delayed
from joblib.externals.loky import get_reusable_executor

from guardian_layer.ai.datasets.windows import LabelledWindows, chunk_rows
from guardian_layer.utils.schema import ChunkRows, SourceReadings, WindowChunk
from research.shared.settings import get_research_settings

logger = logging.getLogger(__name__)

# loky workers spawned later inherit this: N workers must not each start a polars
# thread per core
os.environ.setdefault(
    "POLARS_MAX_THREADS", str(get_research_settings().parallel.polars_threads)
)


@dataclass(frozen=True, slots=True)
class WindowSizes:
    windows: int  # the windows builder.build cuts the source into
    readings: int  # the source's readings
    largest: int  # the readings of its largest window


def worker_count(
    cores: int, available_gb: float, memory_per_worker_gb: float, override: int | None
) -> int:
    """Workers the machine can feed: bounded by cores and by free RAM, never below 1."""
    wanted = override or int(available_gb // memory_per_worker_gb)
    return max(1, min(cores, wanted))


def worker_memory_gb(largest: int, base_gb: float, reading_gb: float) -> float:
    """One worker's peak for a build: it holds one window (``largest`` readings) as
    Sensors at a time."""
    return base_gb + largest * reading_gb


def usable_memory_gb(
    available_gb: float,
    readings: int,
    chunk_reading_gb: float,
    chunks_per_worker: int,
    memory_share: float,
) -> float:
    """The free RAM the workers' windows may take: a share of it, less the chunks in
    flight (workers x chunk size = readings / chunks_per_worker, whatever the
    worker count)."""
    in_flight = readings * chunk_reading_gb / chunks_per_worker
    return available_gb * memory_share - in_flight


def machine_workers(sizes: WindowSizes) -> int:
    """Workers for one build of these windows on this machine's cores and free RAM
    now; a warning when even one worker may not fit (a window is never split: its
    features read it whole)."""
    settings = get_research_settings().parallel
    available_gb = psutil.virtual_memory().available / 1024**3
    needed = worker_memory_gb(
        sizes.largest, settings.worker_base_gb, settings.window_reading_gb
    )
    usable = usable_memory_gb(
        available_gb,
        sizes.readings,
        settings.chunk_reading_gb,
        settings.chunks_per_worker,
        settings.memory_share,
    )
    if needed > usable:
        logger.warning(
            "A %d-reading window needs about %.1f GB, more than the %.1f GB the "
            "workers may use",
            sizes.largest,
            needed,
            usable,
        )
    # joblib's count respects CPU affinity and container CPU quotas, os's does not
    return worker_count(cpu_count(), usable, needed, settings.workers)


def chunk_count(windows: int, workers: int, chunks_per_worker: int) -> int:
    """Chunks to cut the windows into: a few per worker, never more than windows."""
    return max(1, min(windows, workers * chunks_per_worker))


def window_sizes(builder: LabelledWindows, data: SourceReadings) -> WindowSizes:
    """The windows builder.build cuts ``data`` into, and their readings."""
    window_slots = builder.slots_per_window(float(data.info.sample_seconds))
    _, counts = np.unique(data.readings.slot // window_slots, return_counts=True)
    return WindowSizes(len(counts), int(counts.sum()), int(counts.max(initial=0)))


class ChunkPool:
    """loky workers that turn one build's window chunks into rows. Builds run one
    after another, so there is no nested pool; every pool shares loky's one
    executor, which resizes to each pool's worker count (only the extra workers
    start or stop). Its ``run`` is a ChunkRunner."""

    def __init__(self, workers: int, chunks: int) -> None:
        self.workers = workers
        self.chunks = chunks

    def run(self, chunks: list[WindowChunk]) -> list[ChunkRows]:
        """chunk_rows of each chunk, in the chunks' order; a chunk's error re-raises."""
        # a Parallel per run: loky reuses its workers while the arguments match, and
        # a held one would break once another loky user (another n_jobs) replaced
        # the shared executor; Parallel returns a list here (its stubs say generator)
        parallel = Parallel(n_jobs=self.workers, return_as="list")
        return cast(list[ChunkRows], parallel(delayed(chunk_rows)(c) for c in chunks))


def sized_pool(builder: LabelledWindows, data: SourceReadings) -> ChunkPool:
    """A pool for one build of ``data``: workers sized from its windows and the free
    RAM at this moment, a few chunks a worker."""
    sizes = window_sizes(builder, data)
    workers = machine_workers(sizes)
    if workers < (cpu_count()):
        # idle loky workers of an earlier, larger build keep their peak RAM for up to
        # 300 s (and a 1-worker build runs in this process, beside them): stop them,
        # then read the free RAM again; shortcut: a build below the cores always
        # restarts its workers (a few seconds), track loky's size if that adds up
        reset_chunk_pool()
        workers = machine_workers(sizes)
    chunks_per_worker = get_research_settings().parallel.chunks_per_worker
    chunks = chunk_count(sizes.windows, workers, chunks_per_worker)
    logger.info(
        "%s: %d workers, %d chunks (%s)", data.info.source, workers, chunks, sizes
    )
    return ChunkPool(workers, chunks)


def reset_chunk_pool() -> None:
    """Stop loky's idle workers (tests, or after changing the settings): the next
    pool's workers start fresh, reading the settings files as they are then."""
    get_reusable_executor().shutdown(wait=True, kill_workers=True)
