"""Bit-for-bit equivalence and edge-case tests for the array table build (#169)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
from pydantic import ValidationError

from guardian_layer.ai.datasets.windows import LabelledWindows
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import LongPreProcess
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import get_dataset_settings
from guardian_layer.utils.schema import (
    LabeledReading,
    Metadata,
    Sensor,
    SourceReadings,
    WindowDataset,
)
from research.shared import long_window
from research.shared.arrays.columns import LongColumns
from research.shared.arrays.exceptions import UnknownRunner, UntrustedChunk
from research.shared.arrays.readings import (
    deduplicate_orders,
    first_arrivals,
    reading_times,
)
from research.shared.arrays.registry import make_runner
from research.shared.arrays.reuse import window_starts
from research.shared.arrays.runner import ArrayRunner, ObjectRunner
from research.shared.arrays.schema import LongTableSpec, RunnerInputs
from research.shared.arrays.series import by_sensor
from research.shared.arrays.short_columns import ShortColumns
from research.shared.long_window import (
    ensure_long_tables,
    long_and_base,
    long_columns,
    long_extra_methods,
    long_kinds,
    long_table_path,
    wide_long_columns,
    wide_long_window,
)
from research.shared.parallel import (
    ChunkPool,
    WindowSizes,
    pool_workers,
    reset_chunk_pool,
    sized_pool,
)
from research.shared.settings import ParallelSettings, get_research_settings
from research.shared.short_window import (
    CLEAN_REGISTRY,
    short_kinds,
    short_settings,
    whole_second_window,
    wide_keys,
    wide_window,
)


def make_dirty_source(
    source_name: str,
    period: float,
    num_windows: int,
    readings_per_window: int,
    window_seconds: float,
    *,
    window_gap_windows: int = 1,
    anchor: datetime = datetime(2024, 1, 1, 0, 0, 0, tzinfo=UTC),
) -> SourceReadings:
    """Build a dirty SourceReadings fixture covering subtle object/array parity traps:
    - corrupt first packet on a peer (flips series.base vs series.long order and range)
    - duplicate packet orders, out-of-order within & beyond tolerance
    - repeated timestamps in the same slot
    - missing & non-finite ranges with cluster peer fallback
    - invalid & missing lat/lon before valid coordinates
    - flat/constant sensor in one window
    """
    rng = np.random.default_rng(42)
    ds_settings = (
        get_dataset_settings().long_window(window_seconds)
        if window_seconds >= 3600
        else short_settings()
    )
    every_hours = ds_settings.injection.sample_every_hours.get(source_name, 1)
    hour0 = int(anchor.timestamp()) // 3600
    base_time = datetime.fromtimestamp((hour0 - hour0 % every_hours) * 3600, UTC)
    window_slots = max(1, round(window_seconds / period))

    specs: list[tuple[str, str, str, float | None, float | None]] = [
        # s0 has no range -> inherits cluster c1's first surviving peer with valid range
        (f"{source_name}:1:temperature", "c1", "temperature", None, None),
        # s1 has valid range -> c1 fallback (corrupt first packet -> s3 beats in base)
        (f"{source_name}:2:temperature", "c1", "temperature", 0.0, 100.0),
        # s2 has non-finite range -> skipped by find_range / valid_ranges
        (f"{source_name}:3:pressure", "c1", "pressure", float("inf"), 10.0),
        # s3 has a different valid range in c1 -> arrival order decides s0's range
        (f"{source_name}:4:temperature", "c1", "temperature", -10.0, 200.0),
        # s4 alone in cluster c2, no valid coordinates
        (f"{source_name}:5:humidity", "c2", "humidity", 0.0, 100.0),
    ]

    readings: list[LabeledReading] = []
    for w in range(num_windows):
        w_start = w * window_gap_windows * window_slots
        for i in range(readings_per_window):
            slot = w_start + i * max(1, window_slots // readings_per_window)
            ts = base_time + timedelta(seconds=slot * period)
            for s_idx, (sid, cid, stype, lo, hi) in enumerate(specs):
                p_order = w * 1000 + i * 2 + 10
                lat: float | None = 36.8 + 0.01 * s_idx
                lon: float | None = 10.2 + 0.01 * s_idx

                if s_idx == 1 and i == 0:
                    # corrupt far packet order on s1's first arrival in the window
                    p_order = 9_999_999
                elif s_idx == 0 and i == 1:
                    # duplicate packet order
                    p_order = w * 1000 + 10
                elif s_idx == 0 and i == 3:
                    # out-of-order within tolerance (behind by 1)
                    p_order = w * 1000 + 4 + 10 - 1
                elif s_idx == 2 and i == 5:
                    # out-of-order beyond tolerance (replay)
                    p_order = w * 1000 + 10 - 50
                elif s_idx == 3 and i == 0:
                    # out-of-range coordinates before valid ones
                    lat, lon = 95.0, 200.0
                elif s_idx == 3 and i == 1:
                    lat, lon = None, None
                elif s_idx == 4:
                    lat, lon = None, None

                if s_idx == 1 and w == 1:
                    val = 25.0
                else:
                    val = float(
                        20.0 + 5.0 * np.sin(0.3 * i + s_idx) + rng.normal(0, 0.5)
                    )

                sensor = Sensor.model_validate(
                    {
                        "sensor_id": sid,
                        "cluster_id": cid,
                        "value": val,
                        "unit": "C" if stype == "temperature" else "%",
                        "timestamp": ts,
                        "metadata": Metadata(
                            lat=lat,
                            lon=lon,
                            packet_order=p_order,
                            type=stype,
                            lower_range=lo,
                            upper_range=hi,
                        ),
                    },
                    context={"trusted": True},
                )
                readings.append(LabeledReading(sensor))

                if s_idx == 2 and i == 4 and sensor.metadata is not None:
                    # repeated timestamp (same slot, different packet_order)
                    sensor2 = sensor.model_copy(
                        update={
                            "value": val + 1.5,
                            "metadata": sensor.metadata.model_copy(
                                update={"packet_order": p_order + 1}
                            ),
                        }
                    )
                    readings.append(LabeledReading(sensor2))

    builder = LabelledWindows(ds_settings, method="none")
    return builder.read(source_name, readings)


def assert_bit_identical(left: WindowDataset, right: WindowDataset) -> None:
    """Assert two WindowDatasets match bit-for-bit on features and metadata."""
    assert left.features.shape == right.features.shape
    assert np.array_equal(left.features.view(np.int64), right.features.view(np.int64))
    for field in (
        "label",
        "kind",
        "sensor_type",
        "real_fault",
        "event",
        "source_label",
        "train",
        "late",
        "out_of_range",
        "sensor_id",
        "window",
        "dataset",
    ):
        assert np.array_equal(getattr(left, field), getattr(right, field)), field


@pytest.fixture(scope="module")
def dirty_long_source() -> SourceReadings:
    return make_dirty_source(
        "intel_lab", 30.0, num_windows=4, readings_per_window=30, window_seconds=21600.0
    )


@pytest.fixture(scope="module")
def dirty_short_source() -> SourceReadings:
    return make_dirty_source(
        "grid_frequency_100ms",
        0.1,
        num_windows=4,
        readings_per_window=25,
        window_seconds=20.0,
    )


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("workers", [1, 2])
def test_long_arrays_and_reuse_match_objects_bit_for_bit(
    dirty_long_source: SourceReadings,
    tmp_path: Path,
    wide: bool,
    workers: int,
) -> None:
    window_seconds = 21600.0
    long_preprocess = LongPreProcess(
        PreProcess(), Decompose(), get_settings().long_window
    )
    builder = LabelledWindows(
        get_dataset_settings().long_window(window_seconds), method="none"
    )
    keys = wide_long_columns() if wide else long_columns()
    process = partial(wide_long_window if wide else long_and_base, long_preprocess)
    table = LongColumns(long_preprocess, wide, long_extra_methods())
    clean_path = tmp_path / f"long_clean_{wide}_{workers}.pkl"
    pool = ChunkPool(workers=workers, chunks=2)
    inputs = RunnerInputs(pool, table, builder, dirty_long_source, keys, clean_path)

    try:
        for seed in (0, 1):
            expected = builder.build(
                dirty_long_source,
                seed,
                long_kinds(),
                process,
                keys,
                chunks=pool.chunks,
                run=ObjectRunner(pool).run,
                trusted=True,
            )
            arr_built = builder.build(
                dirty_long_source,
                seed,
                long_kinds(),
                process,
                keys,
                chunks=pool.chunks,
                run=ArrayRunner(table, pool.workers).run,
                trusted=True,
            )
            reuse_built = builder.build(
                dirty_long_source,
                seed,
                long_kinds(),
                process,
                keys,
                chunks=pool.chunks,
                run=make_runner("arrays", inputs).run,
                trusted=True,
            )
            assert_bit_identical(expected, arr_built)
            assert_bit_identical(expected, reuse_built)
        assert clean_path.exists()
    finally:
        if workers > 1:
            reset_chunk_pool()


@pytest.mark.parametrize("whole_second", [False, True])
@pytest.mark.parametrize("clean", [None, "none", "median", "ema", "kalman"])
def test_short_arrays_and_reuse_match_objects_bit_for_bit(
    dirty_short_source: SourceReadings,
    tmp_path: Path,
    whole_second: bool,
    clean: str | None,
) -> None:
    builder = LabelledWindows(
        short_settings(), method="none", preprocessor=PreProcess("none")
    )
    methods = tuple(get_research_settings().common.methods[1:])
    process = whole_second_window if whole_second else wide_window
    if clean is not None:
        process = partial(process, clean=clean)
    table = ShortColumns(
        None if clean is None else CLEAN_REGISTRY[clean], whole_second, methods
    )
    clean_path = tmp_path / f"short_clean_{whole_second}_{clean}.pkl"
    pool = ChunkPool(workers=1, chunks=2)
    inputs = RunnerInputs(
        pool, table, builder, dirty_short_source, wide_keys(), clean_path
    )

    for seed in (0, 1):
        expected = builder.build(
            dirty_short_source,
            seed,
            short_kinds(),
            process,
            wide_keys(),
            chunks=pool.chunks,
            run=ObjectRunner(pool).run,
            trusted=True,
        )
        arr_built = builder.build(
            dirty_short_source,
            seed,
            short_kinds(),
            process,
            wide_keys(),
            chunks=pool.chunks,
            run=ArrayRunner(table, pool.workers).run,
            trusted=True,
        )
        reuse_built = builder.build(
            dirty_short_source,
            seed,
            short_kinds(),
            process,
            wide_keys(),
            chunks=pool.chunks,
            run=make_runner("arrays", inputs).run,
            trusted=True,
        )
        assert_bit_identical(expected, arr_built)
        assert_bit_identical(expected, reuse_built)
    assert clean_path.exists()


def test_window_starts_is_sparse_for_large_time_gaps(tmp_path: Path) -> None:
    # Two windows ~10 years apart: a dense arange(window[-1] + 1) would allocate >15M
    # ints even though only 2 windows exist. Align the gap to every_hours so both
    # windows fall inside a sampled block.
    every_hours = short_settings().injection.sample_every_hours.get(
        "grid_frequency_100ms", 1
    )
    windows_per_block_step = every_hours * (3600 // 20)
    sparse_gap = (15_000_000 // windows_per_block_step + 1) * windows_per_block_step
    data = make_dirty_source(
        "grid_frequency_100ms",
        0.1,
        num_windows=2,
        readings_per_window=20,
        window_seconds=20.0,
        window_gap_windows=sparse_gap,
        anchor=datetime(2010, 1, 1, 0, 0, 0, tzinfo=UTC),
    )
    builder = LabelledWindows(
        short_settings(), method="none", preprocessor=PreProcess("none")
    )
    starts = window_starts(builder, data)
    assert len(starts) == 2
    assert max(starts) >= 15_000_000

    table = ShortColumns(None, False, tuple(get_research_settings().common.methods[1:]))
    pool = ChunkPool(workers=1, chunks=2)
    inputs = RunnerInputs(
        pool, table, builder, data, wide_keys(), tmp_path / "sparse_clean.pkl"
    )
    expected = builder.build(
        data,
        0,
        short_kinds(),
        wide_window,
        wide_keys(),
        chunks=pool.chunks,
        run=ObjectRunner(pool).run,
        trusted=True,
    )
    actual = builder.build(
        data,
        0,
        short_kinds(),
        wide_window,
        wide_keys(),
        chunks=pool.chunks,
        run=make_runner("arrays", inputs).run,
        trusted=True,
    )
    assert_bit_identical(expected, actual)


def test_empty_arrays_and_error_guards(
    dirty_short_source: SourceReadings, tmp_path: Path
) -> None:
    empty_i = np.array([], dtype=np.int64)
    rt = reading_times(datetime(2024, 1, 1, tzinfo=UTC), 1.0, empty_i)
    assert len(rt) == 0 and rt.dtype == np.float64
    fa = first_arrivals(empty_i, empty_i)
    assert len(fa) == 0 and fa.dtype == np.bool_
    kept, counters = deduplicate_orders(empty_i, empty_i, ("duplicate_count",), 100, 5)
    assert len(kept) == 0 and counters == {}
    assert by_sensor(empty_i, empty_i) == []

    builder = LabelledWindows(
        short_settings(), method="none", preprocessor=PreProcess("none")
    )
    table = ShortColumns(None, False, tuple(get_research_settings().common.methods[1:]))
    with pytest.raises(UntrustedChunk) as exc_info:
        builder.build(
            dirty_short_source,
            0,
            short_kinds(),
            wide_window,
            wide_keys(),
            chunks=1,
            run=ArrayRunner(table, workers=1).run,
            trusted=False,
        )
    assert not isinstance(exc_info.value, ValueError)

    inputs = RunnerInputs(
        ChunkPool(1, 1),
        table,
        builder,
        dirty_short_source,
        wide_keys(),
        tmp_path / "unused.pkl",
    )
    with pytest.raises(UnknownRunner):
        make_runner("unknown_runner", inputs)


def test_pool_workers_respects_override_without_restarting_pool() -> None:
    override_settings = get_research_settings().parallel.model_copy(
        update={"workers": 1}
    )
    reset_chunk_pool()
    with mock.patch("research.shared.parallel.reset_chunk_pool") as mocked_reset:
        w1 = pool_workers(WindowSizes(10, 1000, 100), "arrays", override_settings)
        w2 = pool_workers(WindowSizes(20, 2000, 100), "arrays", override_settings)
    assert (w1, w2) == (1, 1)
    assert mocked_reset.call_count == 0
    reset_chunk_pool()


def test_sized_pool_caps_workers_to_chunks(
    dirty_long_source: SourceReadings,
) -> None:
    builder = LabelledWindows(
        get_dataset_settings().long_window(21600.0), method="none"
    )
    with mock.patch("research.shared.parallel.pool_workers", return_value=12):
        pool = sized_pool(builder, dirty_long_source, "arrays")
    assert (pool.workers, pool.chunks) == (4, 4)
    assert pool.workers <= pool.chunks


def test_parallel_settings_requires_all_runner_memory_entries() -> None:
    raw = get_research_settings().parallel.model_dump()
    raw["window_reading_gb"] = {"objects": 3.5e-6}
    with pytest.raises(ValidationError, match="missing window_reading_gb entries"):
        ParallelSettings(**raw)


def test_ensure_long_tables_deduplicates_specs_and_resumes_parts(
    dirty_long_source: SourceReadings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GUARDIAN_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        long_window,
        "data_key",
        lambda names, settings: {name: "fixed" for name in names},
    )
    reads: list[str] = []

    def fake_long_source(name: str) -> SourceReadings:
        reads.append(name)
        return dirty_long_source

    monkeypatch.setattr(long_window, "long_source", fake_long_source)

    # Duplicate specs mapping to the exact same cached table must read & build once
    spec = LongTableSpec(seed=0, long_window=None, wide=False)
    ensure_long_tables(21600.0, (spec, spec), sources=("intel_lab",))
    assert reads == ["intel_lab"]
    table_path = long_table_path(21600.0, 0, ("intel_lab",))
    assert table_path.exists()

    # A second call when already cached does not re-read
    ensure_long_tables(21600.0, (spec,), sources=("intel_lab",))
    assert reads == ["intel_lab"]

    # Resume check: pre-existing saved part is reused without re-reading that source
    spec1 = LongTableSpec(seed=1, long_window=None, wide=False)
    path1 = long_table_path(21600.0, 1, ("intel_lab",))
    part_path = long_window.parts_folder(path1) / "intel_lab.pkl"
    loaded_table = long_window.load_table(table_path)
    long_window.save_part(loaded_table, part_path)
    ensure_long_tables(21600.0, (spec1,), sources=("intel_lab",))
    assert reads == ["intel_lab"]
    assert path1.exists()
    assert not long_window.parts_folder(path1).exists()
    assert isinstance(long_window.load_table(path1), WindowDataset)
    reset_chunk_pool()


def test_research_yaml_parallel_settings_are_valid() -> None:
    parallel = get_research_settings().parallel
    assert set(parallel.window_reading_gb) == {"objects", "arrays"}
    assert parallel.blas_threads >= 1
    assert parallel.polars_threads >= 1
