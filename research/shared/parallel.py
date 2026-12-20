"""Worker and chunk counts for the research notebooks' process pools, and the pool
that builds each research table's window chunks, sized per build (#134)."""

import logging
import os
from collections.abc import Iterable
from dataclasses import dataclass
from threading import Lock
from typing import Any, cast

import numpy as np
import psutil
from joblib import Parallel, cpu_count, delayed, parallel_config
from joblib.externals.loky import get_reusable_executor
from threadpoolctl import threadpool_limits

from guardian_layer.ai.datasets.windows import LabelledWindows, chunk_rows
from guardian_layer.utils.schema import ChunkRows, SourceReadings, WindowChunk
from research.shared.settings import (
    ParallelSettings,
    TableRunnerName,
    get_research_settings,
)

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


@dataclass(frozen=True, slots=True)
class PoolSize:
    """One build's windows, the table runner and settings it was sized for, and the
    workers it got."""

    sizes: WindowSizes
    runner: TableRunnerName
    settings: ParallelSettings
    workers: int


_pool_lock = Lock()
# the last pool sized_pool made, until reset_chunk_pool stops its workers
_last_pool: PoolSize | None = None


def worker_count(
    cores: int, available_gb: float, memory_per_worker_gb: float, override: int | None
) -> int:
    """Workers the machine can feed: bounded by cores and by free RAM, never below 1."""
    wanted = override or int(available_gb // memory_per_worker_gb)
    return max(1, min(cores, wanted))


def worker_memory_gb(largest: int, base_gb: float, reading_gb: float) -> float:
    """One worker's peak for a build: it holds one window (``largest`` readings) at
    a time."""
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


def machine_workers(
    sizes: WindowSizes,
    runner: TableRunnerName,
    settings: ParallelSettings | None = None,
) -> int:
    """Workers for one build of these windows by this table runner on this machine's
    cores and free RAM now; a warning when even one worker may not fit (a window is
    never split: its features read it whole)."""
    if settings is None:
        settings = get_research_settings().parallel
    available_gb = psutil.virtual_memory().available / 1024**3
    needed = worker_memory_gb(
        sizes.largest, settings.worker_base_gb, settings.window_reading_gb[runner]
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


def run_chunk_calls(calls: Iterable[Any], workers: int) -> list[Any]:
    """Each delayed call's result, in order, in loky workers (one worker: in this
    process, as joblib runs it). Every process uses blas_threads BLAS threads, so a
    table is the same to the last bit on any machine. The arguments go through the
    pipe: joblib would first write each array over 1 MB to a temp file, which cost
    intel_lab's long build about 1.3 s a seed (#169)."""
    threads = get_research_settings().parallel.blas_threads
    # Parallel returns a list here (its stubs say generator)
    with (
        parallel_config(backend="loky", inner_max_num_threads=threads, max_nbytes=None),
        threadpool_limits(limits=threads, user_api="blas"),
    ):
        return cast(list[Any], Parallel(n_jobs=workers, return_as="list")(calls))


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
        # the shared executor
        calls = (delayed(chunk_rows)(c) for c in chunks)
        return cast(list[ChunkRows], run_chunk_calls(calls, self.workers))


def pool_workers(
    sizes: WindowSizes, runner: TableRunnerName, settings: ParallelSettings
) -> int:
    """Workers for one build: the last build's when it was of the same windows by the
    same runner and settings (its workers already hold that build's peak: nothing
    to stop, #169), else machine_workers."""
    global _last_pool
    with _pool_lock:
        last = _last_pool
    if last is not None and (last.sizes, last.runner, last.settings) == (
        sizes,
        runner,
        settings,
    ):
        # shortcut: the free RAM is not read again, so another program's growth since
        # the last build goes unseen; reset_chunk_pool forces a fresh count
        return last.workers
    workers = machine_workers(sizes, runner, settings)
    cores = cpu_count()
    cap = cores if settings.workers is None else min(cores, settings.workers)
    if workers < cap:
        # idle loky workers of an earlier, larger build keep their peak RAM for up to
        # 300 s (and a 1-worker build runs in this process, beside them): stop them,
        # then read the free RAM again
        reset_chunk_pool()
        workers = machine_workers(sizes, runner, settings)
    with _pool_lock:
        _last_pool = PoolSize(sizes, runner, settings, workers)
    return workers


def sized_pool(
    builder: LabelledWindows,
    data: SourceReadings,
    runner: TableRunnerName = "objects",
) -> ChunkPool:
    """A pool for one build of ``data`` by this table runner (generator and datasets
    builds default to the objects one): workers sized from its windows and the free
    RAM, a few chunks a worker."""
    sizes = window_sizes(builder, data)
    settings = get_research_settings().parallel
    workers = pool_workers(sizes, runner, settings)
    chunks = chunk_count(sizes.windows, workers, settings.chunks_per_worker)
    workers = min(workers, chunks)
    logger.info(
        "%s: %d workers, %d chunks (%s)", data.info.source, workers, chunks, sizes
    )
    return ChunkPool(workers, chunks)


def reset_chunk_pool() -> None:
    """Stop loky's idle workers (tests, or after changing the settings): the next
    pool's workers start fresh, reading the settings files as they are then, and
    its size is measured again."""
    global _last_pool
    get_reusable_executor().shutdown(wait=True, kill_workers=True)
    with _pool_lock:
        _last_pool = None
