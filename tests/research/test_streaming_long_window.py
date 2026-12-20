"""Tests for block-streamed long-window table building (#186)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
import yaml

from guardian_layer.ai.datasets.parquet.export import ParquetExporter
from guardian_layer.ai.datasets.screening import CleanScreen
from guardian_layer.ai.datasets.streaming import BlockStreamBuilder
from guardian_layer.ai.datasets.windows import LabelledWindows, run_sequential
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import LongPreProcess
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import (
    DatasetSettings,
    get_dataset_settings,
)
from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.schema import LabeledReading, Metadata, Sensor, WindowDataset
from research.shared import long_window
from research.shared.arrays import reuse
from research.shared.arrays.columns import LongColumns
from research.shared.arrays.reuse import cached_clean_columns
from research.shared.arrays.schema import LongTableSpec, RunnerInputs
from research.shared.long_window import (
    can_stream_pair,
    ensure_long_tables,
    long_and_base,
    long_columns,
    long_extra_methods,
    long_key,
    long_kinds,
    long_table,
    should_stream,
    stream_long_source,
)
from research.shared.parallel import ChunkPool, reset_chunk_pool
from research.shared.settings import reset_research_settings

# 2024-01-06T00:00:00Z = 2466 * 192 * 3600: hour % 192 == 0 at block starts
START = datetime(2024, 1, 6, 0, 0, 0, tzinfo=UTC)
PERIOD = 1800.0  # 30 minutes -> 48 slots per 24h day
EVERY_HOURS = 192  # 8 days
BLOCK_HOURS = 96  # 4 days -> 4 daily windows per block
WINDOW_SECONDS = 86400.0  # 24h windows -> 48 slots/window
SLOTS_PER_BLOCK = 192  # 4 days * 48 slots/day


@pytest.fixture(autouse=True)
def reset_dataset_and_pool_state() -> Iterator[None]:
    """Keep dataset settings cache, research settings, and loky pool isolated."""
    get_dataset_settings.cache_clear()
    reset_research_settings()
    yield
    get_dataset_settings.cache_clear()
    reset_research_settings()
    reset_chunk_pool()


def make_reading(
    source: str,
    station: str,
    kind: str,
    value: float,
    timestamp: datetime,
    packet_order: int,
    *,
    lower_range: float | None = None,
    upper_range: float | None = None,
) -> LabeledReading:
    sensor = Sensor(
        sensor_id=f"{source}:{station}:{kind}",
        cluster_id=f"{source}:{kind}",
        value=value,
        unit="C" if kind == "temperature" else "%",
        timestamp=timestamp,
        metadata=Metadata(
            lat=41.88 + 0.01 * int(station),
            lon=-87.63 + 0.01 * int(station),
            packet_order=packet_order,
            type=kind,
            lower_range=lower_range,
            upper_range=upper_range,
        ),
    )
    return LabeledReading(sensor=sensor)


def build_block_readings(
    source: str = "src",
    *,
    block_ids: tuple[int, ...] = (0, 1, 2),
    slots_by_block: dict[int, tuple[int, ...]] | None = None,
    include_skipped: bool = True,
    only_skipped: bool = False,
    seed: int = 7,
) -> list[LabeledReading]:
    """Build synthetic multi-block 4-day readings aligned to 192h UTC cycles."""
    rng = np.random.default_rng(seed)
    stations = ("1", "2", "10")
    orders: defaultdict[str, int] = defaultdict(int)
    readings: list[LabeledReading] = []

    for block_id in block_ids:
        block_start = START + timedelta(hours=block_id * EVERY_HOURS)
        slots = (
            slots_by_block[block_id]
            if slots_by_block and block_id in slots_by_block
            else tuple(range(SLOTS_PER_BLOCK))
        )
        for slot in slots:
            ts = block_start + timedelta(seconds=slot * PERIOD)
            if not only_skipped:
                for s_idx, station in enumerate(stations):
                    for k_idx, kind in enumerate(("temperature", "humidity")):
                        sid = f"{source}:{station}:{kind}"
                        orders[sid] += 1
                        val = round(
                            float(15.0 + 10.0 * k_idx + s_idx + rng.normal(0.0, 1.5)),
                            2,
                        )
                        readings.append(
                            make_reading(
                                source,
                                station,
                                kind,
                                val,
                                ts,
                                orders[sid],
                                lower_range=0.0 if kind == "humidity" else None,
                                upper_range=100.0 if kind == "humidity" else None,
                            )
                        )
            if include_skipped or only_skipped:
                sid = f"{source}:1:ep_uptime"
                orders[sid] += 1
                readings.append(
                    make_reading(source, "1", "ep_uptime", float(slot), ts, orders[sid])
                )
    return readings


def configure_and_export(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    readings: list[LabeledReading],
    *,
    stream_above_rows: int = 10,
    every_hours: int = EVERY_HOURS,
    block_hours: int = BLOCK_HOURS,
    skipped_pattern: str | None = "^ep_",
) -> DatasetSettings:
    """Write an isolated datasets.yaml, export Parquet, and configure env vars."""
    root = find_project_root()
    assert root is not None
    raw: dict[str, Any] = yaml.safe_load(
        (root / "config" / "datasets.yaml").read_text(encoding="utf-8")
    )
    parquet_dir = tmp_path / "parquet"
    cache_dir = tmp_path / "cache"
    raw["root"] = str(parquet_dir)
    raw["parquet"]["stream_above_rows"] = stream_above_rows
    raw["injection"]["sample_seconds"][source] = PERIOD
    raw["injection"]["sample_every_hours"][source] = every_hours
    raw["long_injection"]["block_hours"] = block_hours
    raw["long_injection"]["sample_every_hours"][source] = every_hours
    if skipped_pattern is None:
        raw["injection"]["skipped_types"].pop(source, None)
    else:
        raw["injection"]["skipped_types"][source] = skipped_pattern

    cfg_path = tmp_path / "datasets.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_DATASETS_CONFIG", str(cfg_path))
    monkeypatch.setenv("GUARDIAN_DATA_DIR", str(cache_dir))

    research_raw: dict[str, Any] = yaml.safe_load(
        (root / "config" / "research.yaml").read_text(encoding="utf-8")
    )
    research_raw["parallel"]["workers"] = 2
    research_cfg = tmp_path / "research.yaml"
    research_cfg.write_text(yaml.safe_dump(research_raw), encoding="utf-8")
    monkeypatch.setenv("GUARDIAN_RESEARCH_CONFIG", str(research_cfg))
    get_dataset_settings.cache_clear()
    reset_research_settings()

    settings = get_dataset_settings()
    ParquetExporter(settings, load=lambda name, _s: readings).export(
        [source], parquet_dir
    )
    return settings


def _fail_manifest(_folder: Path) -> Any:
    raise AssertionError("read_manifest should not be called")


def _fail_long_source(name: str) -> Any:
    raise AssertionError(f"long_source({name!r}) must not be called when streaming")


def _fail_build_block(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("boom inside block")


def _spy_prepare(
    calls: list[int],
    orig: Any,
    self: BlockStreamBuilder,
    plan: Any,
    block: Any,
) -> Any:
    calls.append(block.block_id)
    return orig(self, plan, block)


def _spy_reset(calls: list[int], orig: Any) -> None:
    calls.append(1)
    orig()


def _spy_stream(
    calls: list[tuple[str, float, int]],
    orig: Any,
    name: str,
    window_seconds: float,
    specs: Any,
) -> Any:
    calls.append((name, window_seconds, len(specs)))
    return orig(name, window_seconds, specs)


def _spy_window_groups(
    state: dict[str, Any],
    orig: Any,
    self: LabelledWindows,
    data: Any,
    min_samples: int,
    require_eligible: bool = True,
) -> Any:
    if state["in_clean"]:
        state["calls_during_clean"].append(len(data.readings.slot))
    return orig(self, data, min_samples, require_eligible=require_eligible)


def _spy_clean_columns(
    state: dict[str, Any],
    orig: Any,
    *args: Any,
    **kwargs: Any,
) -> Any:
    state["clean_groups_passed"].append(kwargs.get("groups") is not None)
    state["in_clean"] = True
    try:
        return orig(*args, **kwargs)
    finally:
        state["in_clean"] = False


def test_should_stream_and_long_key_marker_and_mocked_data_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readings = build_block_readings("src", block_ids=(0,), include_skipped=False)[:24]
    configure_and_export(tmp_path, monkeypatch, "src", readings, stream_above_rows=100)
    lw = get_settings().long_window
    long_settings = get_dataset_settings().long_window(WINDOW_SECONDS)

    # Unsampled source (every_hours == 1) and overlapping-block source
    # (grid_frequency: 53 <= 96) return False without touching read_manifest.
    with monkeypatch.context() as ctx:
        ctx.setattr(long_window, "read_manifest", _fail_manifest)
        assert not can_stream_pair("intel_lab", long_settings)
        assert not should_stream("intel_lab", long_settings)
        assert not can_stream_pair("grid_frequency", long_settings)
        assert not should_stream("grid_frequency", long_settings)

        # Gap shorter than window_seconds (97 - 96 = 1h = 3600s < 86400s) -> False
        tight = long_settings.model_copy(
            update={
                "injection": long_settings.injection.model_copy(
                    update={"sample_every_hours": {"src": 97}}
                )
            }
        )
        assert not can_stream_pair("src", tight)
        assert not should_stream("src", tight)

    # Sampled source under stream_above_rows (24 <= 100 and 24 <= 50_000_000)
    assert can_stream_pair("src", long_settings)
    assert not should_stream("src", long_settings)
    key_100 = long_key(WINDOW_SECONDS, ("src",), lw, False)

    # Changing stream_above_rows while still above row count keeps long_key identical
    cfg_path = tmp_path / "datasets.yaml"
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["parquet"]["stream_above_rows"] = 50_000_000
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    get_dataset_settings.cache_clear()
    long_settings_high = get_dataset_settings().long_window(WINDOW_SECONDS)
    assert not should_stream("src", long_settings_high)
    key_50m = long_key(WINDOW_SECONDS, ("src",), lw, False)
    assert key_100 == key_50m

    # Sampled source above stream_above_rows (24 > 10) -> True and changes long_key
    raw["parquet"]["stream_above_rows"] = 10
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    get_dataset_settings.cache_clear()
    long_settings_low = get_dataset_settings().long_window(WINDOW_SECONDS)
    assert should_stream("src", long_settings_low)
    key_streamed = long_key(WINDOW_SECONDS, ("src",), lw, False)
    assert key_streamed != key_100

    # Mocked data_key returning {name: "fixed"} must not raise or read manifest
    with monkeypatch.context() as ctx:
        ctx.setattr(long_window, "read_manifest", _fail_manifest)
        ctx.setattr(
            long_window,
            "data_key",
            lambda names, _settings: {name: "fixed" for name in names},
        )
        mocked_key = long_key(WINDOW_SECONDS, ("src", "intel_lab"), lw, False)
        assert isinstance(mocked_key, str) and len(mocked_key) == 12


def test_ensure_long_tables_streams_blocks_once_across_seeds_and_resets_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readings = build_block_readings("src", block_ids=(0, 1, 2))
    configure_and_export(tmp_path, monkeypatch, "src", readings, stream_above_rows=10)

    monkeypatch.setattr(long_window, "long_source", _fail_long_source)

    prepare_calls: list[int] = []
    orig_prepare = BlockStreamBuilder.prepare_block
    monkeypatch.setattr(
        BlockStreamBuilder,
        "prepare_block",
        lambda self, plan, block: _spy_prepare(
            prepare_calls, orig_prepare, self, plan, block
        ),
    )

    reset_calls: list[int] = []
    orig_reset = long_window.reset_chunk_pool
    monkeypatch.setattr(
        long_window, "reset_chunk_pool", partial(_spy_reset, reset_calls, orig_reset)
    )

    specs = (
        LongTableSpec(seed=0, long_window=None, wide=False),
        LongTableSpec(seed=1, long_window=None, wide=False),
    )
    ensure_long_tables(WINDOW_SECONDS, specs, sources=("src",))

    first_block = int(START.timestamp() // 3600) // EVERY_HOURS
    assert prepare_calls == [first_block, first_block + 1, first_block + 2]
    assert len(reset_calls) == 3

    clean_files = sorted((tmp_path / "cache" / "long_clean_columns").glob("*_b*.pkl"))
    assert len(clean_files) == 3

    ds0 = long_table(WINDOW_SECONDS, 0, sources=("src",))
    ds1 = long_table(WINDOW_SECONDS, 1, sources=("src",))
    assert isinstance(ds0, WindowDataset)
    assert isinstance(ds1, WindowDataset)
    assert len(ds0.label) == len(ds1.label)
    assert len(np.unique(ds0.window)) == len(np.unique(ds1.window)) == 12
    assert set(ds0.window.tolist()) == set(ds1.window.tolist())
    assert ds0.label.any() and ds1.label.any()
    assert not np.array_equal(ds0.kind, ds1.kind)
    assert np.array_equal(ds0.label, np.isin(ds0.kind, long_kinds()))
    assert np.array_equal(ds1.label, np.isin(ds1.kind, long_kinds()))

    # Verify zero invisible injected fault labels by comparing each injected row's
    # own features against an uninjected streamed build.
    ds_settings = get_dataset_settings().long_window(WINDOW_SECONDS)
    clean_builder = LabelledWindows(ds_settings, method="none", screen=CleanScreen())
    streamer = BlockStreamBuilder(clean_builder)
    plan = streamer.plan("src")
    all_cols = long_columns()
    long_preprocess = LongPreProcess(
        PreProcess(), Decompose(), get_settings().long_window
    )
    clean_process = partial(long_and_base, long_preprocess)
    own_indices = [
        i
        for i, col in enumerate(all_cols)
        if not col.startswith("spatial_delta_")
        and col
        not in ("neighbor_count", "lw_neighbour_slope_delta", "lw_neighbor_count")
    ]
    clean_rows: dict[tuple[str, int], np.ndarray] = {}
    for block in plan.non_empty_blocks:
        prep = streamer.prepare_block(plan, block)
        part = streamer.build_block(
            plan,
            prep,
            seed=0,
            kinds=(),
            process=clean_process,
            feature_keys=all_cols,
            chunks=1,
            run=run_sequential,
            trusted=True,
        )
        for idx in range(len(part.window)):
            clean_rows[(str(part.sensor_id[idx]), int(part.window[idx]))] = (
                part.features[idx, own_indices]
            )
    for ds in (ds0, ds1):
        for idx in np.flatnonzero(ds.label):
            key = (str(ds.sensor_id[idx]), int(ds.window[idx]))
            assert not np.array_equal(ds.features[idx, own_indices], clean_rows[key])


def test_long_table_dispatches_to_streaming_before_long_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readings = build_block_readings("src", block_ids=(0, 1))
    configure_and_export(tmp_path, monkeypatch, "src", readings, stream_above_rows=10)

    monkeypatch.setattr(long_window, "long_source", _fail_long_source)

    stream_calls: list[tuple[str, float, int]] = []
    orig_stream = long_window.stream_long_source
    monkeypatch.setattr(
        long_window,
        "stream_long_source",
        partial(_spy_stream, stream_calls, orig_stream),
    )

    ds = long_table(WINDOW_SECONDS, 0, sources=("src",))
    assert isinstance(ds, WindowDataset)
    assert len(ds.label) > 0
    assert stream_calls == [("src", WINDOW_SECONDS, 1)]


def test_stream_long_source_skips_no_eligible_windows_and_propagates_read_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. All windows below min_samples -> NoEligibleWindows -> returns [None, ...]
    ineligible = build_block_readings(
        "src",
        block_ids=(0, 1),
        slots_by_block={0: (0, 1), 1: (0, 1)},
        include_skipped=False,
    )
    configure_and_export(
        tmp_path / "no_elig",
        monkeypatch,
        "src",
        ineligible,
        stream_above_rows=5,
        skipped_pattern=None,
    )
    specs = (
        LongTableSpec(seed=0, long_window=None, wide=False),
        LongTableSpec(seed=1, long_window=None, wide=False),
    )
    result = stream_long_source("src", WINDOW_SECONDS, specs)
    assert result == [None, None]
    assert "src 24h: skipped:" in capsys.readouterr().out

    # 2. Pass 1a-i ValueError (e.g. all readings skipped by skipped_types) propagates
    all_skipped = build_block_readings(
        "src",
        block_ids=(0,),
        slots_by_block={0: tuple(range(20))},
        only_skipped=True,
    )
    configure_and_export(
        tmp_path / "read_err",
        monkeypatch,
        "src",
        all_skipped,
        stream_above_rows=5,
        skipped_pattern="^ep_",
    )
    with pytest.raises(ValueError, match="no reading left after skipping"):
        stream_long_source("src", WINDOW_SECONDS, specs)


def test_stream_long_source_handles_zero_eligible_block_with_reuse_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Block 0 has eligible 48-slot windows; block 1 has only 2 readings/day
    # (< min_samples)
    readings = build_block_readings(
        "src",
        block_ids=(0, 1),
        slots_by_block={0: tuple(range(SLOTS_PER_BLOCK)), 1: (0, 1, 48, 49)},
        include_skipped=False,
    )
    configure_and_export(
        tmp_path,
        monkeypatch,
        "src",
        readings,
        stream_above_rows=10,
        skipped_pattern=None,
    )
    specs = (
        LongTableSpec(seed=0, long_window=None, wide=False),
        LongTableSpec(seed=1, long_window=None, wide=False),
    )
    ensure_long_tables(WINDOW_SECONDS, specs, sources=("src",))

    ds0 = long_table(WINDOW_SECONDS, 0, sources=("src",))
    ds1 = long_table(WINDOW_SECONDS, 1, sources=("src",))
    b1_first_win = EVERY_HOURS * 3600 // int(WINDOW_SECONDS)
    assert b1_first_win in set(ds0.window.tolist())
    assert b1_first_win in set(ds1.window.tolist())
    assert len(list((tmp_path / "cache" / "long_clean_columns").glob("*_b*.pkl"))) == 2


def test_stream_long_source_resets_pool_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readings = build_block_readings("src", block_ids=(0, 1))
    configure_and_export(tmp_path, monkeypatch, "src", readings, stream_above_rows=10)

    reset_calls: list[int] = []
    orig_reset = long_window.reset_chunk_pool
    monkeypatch.setattr(
        long_window, "reset_chunk_pool", partial(_spy_reset, reset_calls, orig_reset)
    )
    monkeypatch.setattr(BlockStreamBuilder, "build_block", _fail_build_block)

    with pytest.raises(RuntimeError, match="boom inside block"):
        stream_long_source(
            "src",
            WINDOW_SECONDS,
            (LongTableSpec(seed=0, long_window=None, wide=False),),
        )
    assert len(reset_calls) == 1


def test_stream_long_source_groups_unhashable_long_window_and_wide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readings = build_block_readings("src", block_ids=(0,), include_skipped=False)
    configure_and_export(
        tmp_path,
        monkeypatch,
        "src",
        readings,
        stream_above_rows=10,
        skipped_pattern=None,
    )
    custom_lw = get_settings().long_window.model_copy(update={"grid_seconds": 600})
    specs = (
        LongTableSpec(seed=0, long_window=None, wide=False),
        LongTableSpec(seed=0, long_window=custom_lw, wide=True),
    )
    parts = stream_long_source("src", WINDOW_SECONDS, specs)
    assert len(parts) == 2
    assert parts[0] is not None and parts[1] is not None
    assert parts[0].features.shape[1] < parts[1].features.shape[1]


def test_clean_columns_and_stream_long_source_reuse_prepared_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    readings = build_block_readings("src", block_ids=(0,), include_skipped=False)
    configure_and_export(
        tmp_path,
        monkeypatch,
        "src",
        readings,
        stream_above_rows=10,
        skipped_pattern=None,
    )

    # 1. Direct RunnerInputs(..., groups=prep.groups) skips builder.window_groups
    ds_settings = get_dataset_settings().long_window(WINDOW_SECONDS)
    builder = LabelledWindows(ds_settings, method="none", screen=CleanScreen())
    streamer = BlockStreamBuilder(builder)
    plan = streamer.plan("src")
    prep = streamer.prepare_block(plan, plan.non_empty_blocks[0])
    lw = get_settings().long_window
    long_preprocess = LongPreProcess(PreProcess(), Decompose(), lw)
    inputs = RunnerInputs(
        ChunkPool(workers=1, chunks=2),
        LongColumns(long_preprocess, False, long_extra_methods()),
        builder,
        prep.data,
        long_columns(),
        tmp_path / "direct_clean.pkl",
        require_eligible=False,
        groups=prep.groups,
    )
    with monkeypatch.context() as ctx:
        ctx.setattr(
            builder,
            "window_groups",
            mock.Mock(
                side_effect=AssertionError(
                    "window_groups should not be called by clean_columns"
                )
            ),
        )
        direct_clean = cached_clean_columns(inputs)
    assert len(direct_clean) == len(prep.groups.groups)

    # 2. stream_long_source passes prepared.groups to clean_columns across groups
    state: dict[str, Any] = {
        "in_clean": False,
        "calls_during_clean": [],
        "clean_groups_passed": [],
    }
    orig_window_groups = LabelledWindows.window_groups
    orig_clean_columns = reuse.clean_columns
    monkeypatch.setattr(
        LabelledWindows,
        "window_groups",
        lambda self, data, min_samples, require_eligible=True: _spy_window_groups(
            state, orig_window_groups, self, data, min_samples, require_eligible
        ),
    )
    monkeypatch.setattr(
        reuse,
        "clean_columns",
        partial(_spy_clean_columns, state, orig_clean_columns),
    )

    specs = (
        LongTableSpec(seed=0, long_window=None, wide=False),
        LongTableSpec(seed=0, long_window=None, wide=True),
    )
    parts = stream_long_source("src", WINDOW_SECONDS, specs)
    assert len(parts) == 2
    assert parts[0] is not None and parts[1] is not None
    assert state["clean_groups_passed"] == [True, True]
    assert state["calls_during_clean"] == []
