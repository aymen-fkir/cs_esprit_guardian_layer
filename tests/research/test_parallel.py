"""Worker and chunk counts are sized from the machine, and one chunk pool builds every
research table (#134)."""

from collections.abc import Iterator
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from joblib import Parallel, delayed

from guardian_layer.ai.datasets.windows import LabelledWindows, run_sequential
from guardian_layer.models.dataset import Process
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import LongPreProcess
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.schema import (
    ChunkRows,
    Sensor,
    SourceReadings,
    WindowChunk,
)
from research.shared import long_window, parallel, settings, short_window
from research.shared.long_window import (
    long_and_base,
    long_columns,
    long_table,
    quietly,
    wide_long_columns,
    wide_long_window,
)
from research.shared.parallel import (
    ChunkPool,
    WindowSizes,
    chunk_count,
    machine_workers,
    reset_chunk_pool,
    sized_pool,
    usable_memory_gb,
    window_sizes,
    worker_count,
    worker_memory_gb,
)
from research.shared.settings import ParallelSettings
from research.shared.short_window import (
    cached_short_tables,
    generator_readings,
    short_kinds,
    short_settings,
    whole_second_window,
    wide_keys,
    wide_window,
)


def test_worker_count_bounds() -> None:
    assert worker_count(16, 23.7, 1.0, None) == 16
    assert worker_count(16, 3.0, 1.0, None) == 3
    assert worker_count(2, 0.2, 1.0, None) == 1
    assert worker_count(4, 100.0, 1.0, 9) == 4
    assert worker_count(16, 23.7, 1.0, 5) == 5


def test_chunk_count() -> None:
    assert chunk_count(0, 8, 4) == 1
    assert chunk_count(3, 8, 4) == 3
    assert chunk_count(10_000, 8, 4) == 32


def memory_settings(workers: int | None = None) -> ParallelSettings:
    """0.5 GB a worker plus 1 GB per million window readings; 0.1 GB per million
    source readings in flight over 4 chunks a worker; 80 % of the free RAM."""
    return ParallelSettings(
        workers=workers,
        worker_base_gb=0.5,
        window_reading_gb=1e-6,
        chunk_reading_gb=1e-7,
        memory_share=0.8,
        chunks_per_worker=4,
    )


def build_workers(
    cores: int, available_gb: float, sizes: WindowSizes, settings: ParallelSettings
) -> int:
    """worker_count for one build, from the settings' values (as machine_workers)."""
    return worker_count(
        cores,
        usable_memory_gb(
            available_gb,
            sizes.readings,
            settings.chunk_reading_gb,
            settings.chunks_per_worker,
            settings.memory_share,
        ),
        worker_memory_gb(
            sizes.largest, settings.worker_base_gb, settings.window_reading_gb
        ),
        settings.workers,
    )


def test_build_workers_sizes_by_the_largest_window() -> None:
    # 20 s windows: a worker needs about 0.5 GB, so cores bound it
    short = WindowSizes(windows=10_000, readings=4_000_000, largest=2_000)
    assert build_workers(16, 23.7, short, memory_settings()) == 16
    # usable 10 * 0.8 - 40e6 * 1e-7 / 4 = 7 GB; a worker 0.5 + 1.0 = 1.5 GB: 4
    long = WindowSizes(windows=1_400, readings=40_000_000, largest=1_000_000)
    assert build_workers(16, 10.0, long, memory_settings()) == 4
    # one window larger than the free RAM: still one worker
    huge = WindowSizes(windows=20, readings=30_000_000, largest=6_000_000)
    assert build_workers(16, 6.0, huge, memory_settings()) == 1
    # the override wins over the memory bound, never over the cores
    assert build_workers(16, 6.0, huge, memory_settings(workers=3)) == 3
    assert build_workers(2, 6.0, short, memory_settings(workers=3)) == 2


def test_build_workers_follows_the_free_ram() -> None:
    long = WindowSizes(windows=1_400, readings=40_000_000, largest=1_000_000)
    counts = [build_workers(64, gb, long, memory_settings()) for gb in (4, 8, 16, 32)]
    assert counts == [1, 3, 7, 16]


class FreeRam:
    """psutil.virtual_memory's stand-in: logs each read in ``calls``."""

    def __init__(self, calls: list[str], available_gb: float) -> None:
        self.calls = calls
        self.available = available_gb * 1024**3

    def __call__(self) -> "FreeRam":
        self.calls.append("ram")
        return self


class FakeSettings:
    parallel = memory_settings()


def sizing_calls(monkeypatch: pytest.MonkeyPatch, available_gb: float) -> list[str]:
    """The free-RAM reads and worker shutdowns sized_pool makes for the tiny
    source, on a 16-core machine with this much free RAM."""
    calls: list[str] = []
    monkeypatch.setattr(parallel, "cpu_count", partial(int, 16))
    monkeypatch.setattr(parallel, "get_research_settings", FakeSettings)
    monkeypatch.setattr(parallel.psutil, "virtual_memory", FreeRam(calls, available_gb))
    monkeypatch.setattr(parallel, "reset_chunk_pool", partial(calls.append, "reset"))
    builder = LabelledWindows(short_settings(), method="none")
    parallel.sized_pool(builder, tiny_source("generator"))
    return calls


def test_sized_pool_stops_idle_workers_before_a_smaller_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1 GB free: fewer workers than cores; the idle ones go before RAM is read again
    assert sizing_calls(monkeypatch, 1.0) == ["ram", "reset", "ram"]


def test_sized_pool_keeps_the_workers_of_a_full_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 100 GB free: every core gets a worker, nothing is stopped
    assert sizing_calls(monkeypatch, 100.0) == ["ram"]


def test_machine_workers_is_at_least_one() -> None:
    sizes = WindowSizes(windows=1, readings=1, largest=1)
    assert machine_workers(sizes) >= 1


@pytest.fixture
def small_pool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """A 2-worker chunk pool with 3 chunks a worker, read from a temp YAML, and a
    scratch cache root: tests never write to the real cache."""
    root = find_project_root()
    assert root is not None
    text = (root / "config" / "research.yaml").read_text(encoding="utf-8")
    text = text.replace("workers: null", "workers: 2")
    text = text.replace("chunks_per_worker: 4", "chunks_per_worker: 3")
    config = tmp_path / "research.yaml"
    config.write_text(text, encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_RESEARCH_CONFIG", str(config))
    monkeypatch.setenv("GUARDIAN_DATA_DIR", str(tmp_path / "cache"))
    settings.reset_research_settings()
    reset_chunk_pool()
    yield
    reset_chunk_pool()


class RecordingRun:
    """A chunk runner that keeps the chunks it was given, then runs them in order."""

    def __init__(self) -> None:
        self.chunks: list[WindowChunk] = []

    def __call__(self, chunks: list[WindowChunk]) -> list[ChunkRows]:
        self.chunks.extend(chunks)
        return run_sequential(chunks)


def tiny_source(name: str) -> SourceReadings:
    """100 s of one clean generator run, read for the short windows: 5 windows."""
    builder = LabelledWindows(short_settings(), method="none")
    return builder.read("generator", generator_readings(0, 100))


def tiny_chunks(process: Process, keys: tuple[str, ...]) -> list[WindowChunk]:
    """The tiny source's 5 windows, one chunk each, built with this process."""
    recording = RecordingRun()
    builder = LabelledWindows(short_settings(), method="none")
    builder.build(
        tiny_source("generator"), 0, short_kinds(), process, keys, 5, recording
    )
    return recording.chunks


def assert_same_rows(left: list[ChunkRows], right: list[ChunkRows]) -> None:
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert a.rows == b.rows
        np.testing.assert_array_equal(a.kept, b.kept)


def failing_window(*args: object) -> dict[str, dict[str, float]]:
    """A process that fails in the worker (module-level: loky imports it)."""
    raise RuntimeError("chunk failed")


def settings_window(
    preprocessor: PreProcess, decompose: Decompose, method: str, window: list[Sensor]
) -> dict[str, dict[str, float]]:
    """Each sensor's row: the chunks_per_worker setting the running process reads."""
    value = float(settings.get_research_settings().parallel.chunks_per_worker)
    return {reading.sensor_id: {"chunks_per_worker": value} for reading in window}


@pytest.mark.usefixtures("small_pool")
def test_pool_run_keeps_order() -> None:
    chunks = tiny_chunks(wide_window, wide_keys())
    assert len(chunks) == 5
    assert_same_rows(ChunkPool(2, 5).run(chunks), run_sequential(chunks))


def square(number: int) -> int:
    return number * number


@pytest.mark.usefixtures("small_pool")
def test_pool_survives_another_loky_user() -> None:
    # another n_jobs makes loky replace its shared executor: the pool must still run
    chunks = tiny_chunks(wide_window, wide_keys())
    pool = ChunkPool(2, 5)
    expected = run_sequential(chunks)
    assert_same_rows(pool.run(chunks), expected)
    assert Parallel(n_jobs=3)(delayed(square)(n) for n in range(6)) == [
        0,
        1,
        4,
        9,
        16,
        25,
    ]
    assert_same_rows(pool.run(chunks), expected)


def long_preprocess() -> LongPreProcess:
    return LongPreProcess(PreProcess(), Decompose(), get_settings().long_window)


@pytest.mark.usefixtures("small_pool")
@pytest.mark.parametrize(
    "process",
    ["wide_clean", "whole_clean", "long", "wide_long"],
)
def test_call_site_partials_run_in_spawned_workers(process: str) -> None:
    # the partials the converted call sites pass: pickled to loky's spawned workers
    processes: dict[str, tuple[Process, tuple[str, ...]]] = {
        "wide_clean": (partial(wide_window, clean="kalman"), wide_keys()),
        "whole_clean": (partial(whole_second_window, clean="median"), wide_keys()),
        "long": (
            partial(quietly, partial(long_and_base, long_preprocess())),
            long_columns(),
        ),
        "wide_long": (
            partial(quietly, partial(wide_long_window, long_preprocess())),
            wide_long_columns(),
        ),
    }
    chunks = tiny_chunks(*processes[process])
    assert_same_rows(ChunkPool(2, 5).run(chunks), run_sequential(chunks))


@pytest.mark.usefixtures("small_pool")
def test_pool_workers_read_yaml_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    # the parent's in-memory settings say 9; the workers read the YAML's 3
    parent = settings.get_research_settings()
    changed = parent.model_copy(
        update={"parallel": parent.parallel.model_copy(update={"chunks_per_worker": 9})}
    )
    monkeypatch.setattr(settings, "_settings", changed)
    builder = LabelledWindows(short_settings(), method="none")
    pool = ChunkPool(2, 2)
    built = builder.build(
        tiny_source("generator"),
        0,
        short_kinds(),
        settings_window,
        ("chunks_per_worker",),
        chunks=2,
        run=pool.run,
    )
    assert len(built.features)
    assert set(built.features[:, 0].tolist()) == {3.0}


@pytest.mark.usefixtures("small_pool")
def test_pool_error_propagates_and_caches_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(short_window, "source_readings", tiny_source)
    monkeypatch.setattr(short_window, "wide_window", failing_window)
    with pytest.raises(RuntimeError, match="chunk failed"):
        cached_short_tables(0)
    monkeypatch.setattr(long_window, "long_source", tiny_source)
    monkeypatch.setattr(long_window, "long_and_base", failing_window)
    with pytest.raises(RuntimeError, match="chunk failed"):
        long_table(86400.0, 0, ("generator",))
    assert list(tmp_path.rglob("*.pkl")) == []


@pytest.mark.usefixtures("small_pool")
def test_sized_pool_reads_the_override_and_chunks_per_worker() -> None:
    builder = LabelledWindows(short_settings(), method="none")
    pool = sized_pool(builder, tiny_source("generator"))
    assert pool.workers == 2
    assert pool.chunks == 5  # 5 windows, fewer than 2 workers x 3 chunks


def test_window_sizes_are_the_build_windows() -> None:
    builder = LabelledWindows(short_settings(), method="none")
    data = tiny_source("generator")
    recording = RecordingRun()
    built = builder.build(data, 0, short_kinds(), chunks=99, run=recording)
    sizes = window_sizes(builder, data)
    assert sizes.windows == len(recording.chunks) == 5
    assert sizes.readings == len(data.readings.slot)
    assert sizes.largest == max(len(chunk.slot) for chunk in recording.chunks)
    assert len(np.unique(built.window)) <= 5


def test_sizing_uses_joblibs_cpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    # joblib's count follows CPU affinity and container quotas; os.cpu_count does not
    monkeypatch.setattr(parallel, "cpu_count", partial(int, 3))
    monkeypatch.setattr(parallel, "get_research_settings", FakeSettings)
    monkeypatch.setattr(parallel.psutil, "virtual_memory", FreeRam([], 1000.0))
    assert machine_workers(WindowSizes(windows=10, readings=1_000, largest=100)) == 3
