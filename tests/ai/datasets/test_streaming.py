"""Tests for the two-pass block-streaming dataset builder (#186)."""

import dataclasses
import logging
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from guardian_layer.ai.datasets.parquet.export import ParquetExporter
from guardian_layer.ai.datasets.parquet.reader import ParquetReadings
from guardian_layer.ai.datasets.screening import CleanScreen
from guardian_layer.ai.datasets.streaming import (
    BlockStreamBuilder,
    concat_datasets,
)
from guardian_layer.ai.datasets.windows import (
    LabelledWindows,
    NoEligibleWindows,
    process_window,
    run_sequential,
)
from guardian_layer.models import (
    PreparedBlock,
    SensorGapStats,
    StreamPlan,
    WindowDataset,
)
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.dataset_config import (
    DatasetSettings,
    InjectionSettings,
    ParquetSettings,
    ScreeningSettings,
)
from guardian_layer.utils.schema import (
    Anomalies,
    LabeledReading,
    Metadata,
    Sensor,
)

# 2024-01-06T00:00:00Z = 2466 * 192 * 3600: hour % 192 == 0 at block starts
START = datetime(2024, 1, 6, 0, 0, 0, tzinfo=UTC)
PERIOD = 1800.0  # 30 minutes -> 48 slots per 24h day
EVERY_HOURS = 192  # 8 days
BLOCK_HOURS = 96  # 4 days -> 4 daily windows per block
WINDOW_SECONDS = 86400.0  # 24h windows -> 48 slots/window
SLOTS_PER_BLOCK = 192  # 4 days * 48 slots/day
SLOTS_PER_DAY = 48


@pytest.fixture
def capture_logs(caplog):
    """Attach caplog to streaming, windows, and screening loggers without duplicates."""
    names = (
        "guardian_layer.ai.datasets.streaming",
        "guardian_layer.ai.datasets.windows",
        "guardian_layer.ai.datasets.screening",
    )
    saved = []
    for name in names:
        mod_logger = logging.getLogger(name)
        saved.append((mod_logger, mod_logger.propagate))
        mod_logger.propagate = False
        mod_logger.addHandler(caplog.handler)
        caplog.set_level(logging.DEBUG, logger=name)
    yield caplog
    for mod_logger, propagate in saved:
        mod_logger.removeHandler(caplog.handler)
        mod_logger.propagate = propagate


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
    lat: float | None = None,
    lon: float | None = None,
    label: Anomalies | None = None,
    event: bool = False,
) -> LabeledReading:
    sensor = Sensor(
        sensor_id=f"{source}:{station}:{kind}",
        cluster_id=f"{source}:{kind}",
        value=value,
        unit="u",
        timestamp=timestamp,
        metadata=Metadata(
            lat=lat,
            lon=lon,
            packet_order=packet_order,
            type=kind,
            lower_range=lower_range,
            upper_range=upper_range,
        ),
    )
    return LabeledReading(sensor=sensor, label=label, event=event)


def build_four_block_readings(
    source: str = "src",
    *,
    seed: int = 42,
    include_skipped: bool = True,
    include_fast: bool = True,
    include_discrete: bool = True,
    flat_line_window: bool = True,
    test_block2_scale: float = 1.0,
) -> list[LabeledReading]:
    """4 blocks x 4 days synthetic fixture with 3 stations, 2 base types, skipped, fast,
    discrete, and QARTOD flat-line sensors."""
    rng = np.random.default_rng(seed)
    stations = ("10", "2", "1")
    orders: defaultdict[str, int] = defaultdict(int)
    readings: list[LabeledReading] = []

    for block_id in range(4):
        block_start = START + timedelta(hours=block_id * EVERY_HOURS)
        for slot in range(SLOTS_PER_BLOCK):
            ts = block_start + timedelta(seconds=slot * PERIOD)
            for s_idx, station in enumerate(stations):
                for k_idx, kind in enumerate(("temperature", "humidity")):
                    sid = f"{source}:{station}:{kind}"
                    orders[sid] += 1
                    val = round(
                        float(15.0 + 10 * k_idx + s_idx + rng.normal(0.0, 1.5)), 2
                    )
                    if (
                        flat_line_window
                        and block_id == 0
                        and station == "2"
                        and kind == "temperature"
                        and 48 <= slot < 96
                    ):
                        val = 20.0
                    if block_id == 2 and slot >= 96 and test_block2_scale != 1.0:
                        val = round(val * test_block2_scale, 2)
                    label = (
                        Anomalies.SENSOR_MALFUNCTION
                        if block_id == 1
                        and station == "1"
                        and kind == "humidity"
                        and slot == 50
                        else None
                    )
                    event = (
                        block_id == 3
                        and station == "10"
                        and kind == "temperature"
                        and 10 <= slot < 15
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
                            lat=40.0 + s_idx if station == "1" else None,
                            lon=-3.0 if station == "1" else None,
                            label=label,
                            event=event,
                        )
                    )
            if include_discrete:
                sid = f"{source}:1:discrete"
                orders[sid] += 1
                val = float(
                    round(10.0 + 3.0 * np.sin(slot * 0.35) + rng.normal(0.0, 1.2))
                )
                if block_id == 2 and slot >= 96 and test_block2_scale != 1.0:
                    val = float(round(val * test_block2_scale))
                readings.append(
                    make_reading(source, "1", "discrete", val, ts, orders[sid])
                )
            if include_skipped:
                sid = f"{source}:1:ep_uptime"
                orders[sid] += 1
                readings.append(
                    make_reading(source, "1", "ep_uptime", float(slot), ts, orders[sid])
                )
        if include_fast:
            # 300s spacing < 0.5 * 1800s = 900s -> fast sensor
            for f_idx in range(40):
                fts = block_start + timedelta(seconds=f_idx * 300.0)
                sid = f"{source}:1:fast_sensor"
                orders[sid] += 1
                readings.append(
                    make_reading(
                        source, "1", "fast_sensor", 1.0 + f_idx * 0.1, fts, orders[sid]
                    )
                )
    return readings


def _given_readings(
    source: str,
    readings: list[LabeledReading],
    name: str,
    _settings: DatasetSettings,
) -> list[LabeledReading]:
    assert name == source
    return readings


def export_source(
    tmp_path: Path,
    source: str,
    readings: list[LabeledReading],
    settings: DatasetSettings,
) -> DatasetSettings:
    load = partial(_given_readings, source, readings)
    ParquetExporter(settings, load=load).export([source], tmp_path)
    return settings.model_copy(update={"root": str(tmp_path)})


def streaming_settings(
    source: str = "src",
    *,
    presampled: tuple[str, ...] = (),
    every_hours: int = EVERY_HOURS,
    block_hours: int = BLOCK_HOURS,
    train_share: float = 0.7,
    inject_share: float = 0.5,
    window_seconds: float | None = WINDOW_SECONDS,
    durations: dict[str, tuple[float, float]] | None = None,
    skipped_types: dict[str, str] | None = None,
    sample_seconds: float = PERIOD,
) -> DatasetSettings:
    if durations is None:
        durations = {"stuck": (172800.0, 259200.0), "drift": (172800.0, 259200.0)}
    if skipped_types is None:
        skipped_types = {source: "^ep_"}
    injection = InjectionSettings(
        sample_seconds={source: sample_seconds},
        sample_every_hours={source: every_hours},
        block_hours=block_hours,
        window_seconds=window_seconds,
        train_share=train_share,
        inject_share=inject_share,
        fault_kinds=("stuck", "drift"),
        fabricated_kinds=("sine", "ramp", "pattern", "uniform"),
        durations=durations,
        skipped_types=skipped_types,
        step_seconds=300.0,
    )
    return DatasetSettings(
        injection=injection,
        parquet=ParquetSettings(presampled=presampled),
    )


def screening_for_test() -> CleanScreen:
    return CleanScreen(
        ScreeningSettings(
            flat_line={".*": (6.0, 12.0)},
            spike={".*": (20.0, 40.0)},
            rate_of_change={".*": (30.0, 60.0)},
            gross_range={"humidity": (-10.0, 110.0)},
        )
    )


def assert_same_stats(got, expected) -> None:
    assert got.spreads.keys() == expected.spreads.keys()
    for key in expected.spreads:
        assert got.spreads[key] == pytest.approx(expected.spreads[key])
    assert got.ranges.keys() == expected.ranges.keys()
    for key in expected.ranges:
        assert got.ranges[key] == pytest.approx(expected.ranges[key])
    np.testing.assert_allclose(got.sensor_spread, expected.sensor_spread)
    np.testing.assert_allclose(got.sensor_step, expected.sensor_step)
    np.testing.assert_array_equal(got.own_spread, expected.own_spread)
    np.testing.assert_allclose(got.screen_spread, expected.screen_spread)


def test_stream_plan_matches_single_shot_parity(tmp_path):
    source = "src"
    readings = build_four_block_readings(source)
    settings = export_source(
        tmp_path,
        source,
        readings,
        streaming_settings(source, presampled=(source,)),
    )
    screen = screening_for_test()
    single_builder = LabelledWindows(settings, method="none", screen=screen)
    period, every_hours = single_builder.check_source(source)
    raw = ParquetReadings(settings).raw(source)
    single_data = single_builder.finish(source, raw, period, every_hours)
    single_groups, single_cuts, single_stats, single_dirty = single_builder.screened(
        single_data
    )

    stream_builder = LabelledWindows(settings, method="none", screen=screen)
    streamer = BlockStreamBuilder(stream_builder)
    plan = streamer.plan(source)
    assert isinstance(plan, StreamPlan)
    assert plan.global_start == float(single_data.info.start)
    for field in dataclasses.fields(plan.sensors):
        np.testing.assert_array_equal(
            getattr(plan.sensors, field.name),
            getattr(single_data.sensors, field.name),
            err_msg=field.name,
        )
    assert plan.fast_sensors == frozenset({f"{source}:1:fast_sensor"})

    prepared = [streamer.prepare_block(plan, block) for block in plan.non_empty_blocks]
    assert all(isinstance(p, PreparedBlock) for p in prepared)

    got_train = np.concatenate([p.cuts.train for p in prepared])
    got_late = np.concatenate([p.cuts.late for p in prepared])
    np.testing.assert_array_equal(got_train, single_cuts.train)
    np.testing.assert_array_equal(got_late, single_cuts.late)

    assert_same_stats(plan.stats, single_stats)

    got_dirty = {
        (
            str(plan.sensors.sensor_id[p.groups.group_sensor[g]]),
            int(p.groups.group_window[g]),
        ): bool(p.dirty[g])
        for p in prepared
        for g in range(len(p.dirty))
    }
    expected_dirty = {
        (
            str(single_data.sensors.sensor_id[single_groups.group_sensor[g]]),
            int(single_groups.group_window[g]),
        ): bool(single_dirty[g])
        for g in range(len(single_dirty))
    }
    assert got_dirty == expected_dirty
    assert got_dirty[(f"{source}:2:temperature", 1)] is True

    # Verify presampled packet_order and total window counts match single-shot
    got_packet_order = np.concatenate([p.data.readings.packet_order for p in prepared])
    np.testing.assert_array_equal(got_packet_order, single_data.readings.packet_order)
    got_windows = np.concatenate([p.groups.group_window for p in prepared])
    np.testing.assert_array_equal(got_windows, single_groups.group_window)


def test_straddling_block_screens_once_and_blocks_faults_across_cut(
    tmp_path, capture_logs
):
    source = "src"
    # train_share=0.625 places train_split inside block 2 (16-17 train; 18-19 test)
    base_readings = build_four_block_readings(
        source, include_skipped=False, include_fast=False, flat_line_window=False
    )
    # scaled_readings uses 2.0x on block 2's test days so values shift strongly without
    # triggering QARTOD rate_of_change; test windows stay clean yet never touch stats
    scaled_readings = build_four_block_readings(
        source,
        include_skipped=False,
        include_fast=False,
        flat_line_window=False,
        test_block2_scale=2.0,
    )
    base_settings = export_source(
        tmp_path / "base",
        source,
        base_readings,
        streaming_settings(source, train_share=0.625, inject_share=0.6),
    )
    scaled_settings = export_source(
        tmp_path / "scaled",
        source,
        scaled_readings,
        streaming_settings(source, train_share=0.625, inject_share=0.6),
    )

    screen = screening_for_test()
    base_streamer = BlockStreamBuilder(
        LabelledWindows(base_settings, method="none", screen=screen)
    )
    base_plan = base_streamer.plan(source)

    capture_logs.clear()
    scaled_builder = LabelledWindows(scaled_settings, method="none", screen=screen)
    scaled_streamer = BlockStreamBuilder(scaled_builder)
    scaled_plan = scaled_streamer.plan(source)
    prepared = [
        scaled_streamer.prepare_block(scaled_plan, block)
        for block in scaled_plan.non_empty_blocks
    ]

    # CleanScreen logged once per non-empty block (zero double-logging in Pass 2)
    screen_logs = [
        r for r in capture_logs.records if r.getMessage() == "Screened clean windows"
    ]
    assert len(screen_logs) == len(scaled_plan.non_empty_blocks)

    # Test windows inside block 2 do not affect plan.stats
    assert_same_stats(scaled_plan.stats, base_plan.stats)

    # Block 2 actually straddles the train/test cut and keeps clean test windows
    block2_prep = prepared[2]
    assert block2_prep.cuts.train.any() and (~block2_prep.cuts.train).any()
    assert ((~block2_prep.cuts.train) & block2_prep.groups.clean).any()

    # Verify fault_targets in block 2 never link across train/test or train/late cuts
    eligible_idx = np.flatnonzero(block2_prep.groups.eligible)
    targets = scaled_builder.fault_targets(
        block2_prep.data,
        block2_prep.groups,
        block2_prep.cuts,
        scaled_plan.stats,
        eligible_idx,
    )
    for idx, after in enumerate(targets.following):
        if after >= 0:
            g_before, g_after = eligible_idx[idx], eligible_idx[after]
            assert block2_prep.cuts.train[g_before] == block2_prep.cuts.train[g_after]
            assert block2_prep.cuts.late[g_before] == block2_prep.cuts.late[g_after]

    # Verify injected multi-day stuck/drift faults span 2-3 consecutive days within a
    # 4-day block (and never cross a cut because fault_targets.following stops above)
    keys = PreProcess("none").feature_keys()
    parts = [
        scaled_streamer.build_block(
            scaled_plan,
            p,
            seed=7,
            kinds=("stuck", "drift"),
            process=process_window,
            feature_keys=keys,
            chunks=1,
            run=run_sequential,
        )
        for p in prepared
    ]
    dataset = concat_datasets(parts)
    has_multi_day_run = False
    for sid in np.unique(dataset.sensor_id):
        mask = dataset.sensor_id == sid
        w = dataset.window[mask]
        k = dataset.kind[mask]
        t = dataset.train[mask]
        late = dataset.late[mask]
        run_len = 1
        for i in range(1, len(w)):
            same_side = t[i] == t[i - 1] and late[i] == late[i - 1]
            if (
                k[i] in ("stuck", "drift")
                and k[i] == k[i - 1]
                and w[i] == w[i - 1] + 1
                and same_side
            ):
                run_len += 1
                if 2 <= run_len <= 3:
                    has_multi_day_run = True
            else:
                run_len = 1
    assert has_multi_day_run


def test_empty_skipped_and_zero_eligible_blocks_are_handled_gracefully(tmp_path):
    source = "src"
    rng = np.random.default_rng(1)
    readings: list[LabeledReading] = []
    orders: defaultdict[str, int] = defaultdict(int)

    # 5 blocks: 0 normal, 1 empty, 2 skipped, 3 < min_samples, 4 normal
    for block_id in (0, 2, 3, 4):
        block_start = START + timedelta(hours=block_id * EVERY_HOURS)
        if block_id == 2:
            for slot in range(10):
                ts = block_start + timedelta(seconds=slot * PERIOD)
                sid = f"{source}:1:ep_uptime"
                orders[sid] += 1
                readings.append(
                    make_reading(source, "1", "ep_uptime", float(slot), ts, orders[sid])
                )
            continue
        slots = range(SLOTS_PER_BLOCK) if block_id in (0, 4) else (0, 1, 48, 49)
        for slot in slots:
            ts = block_start + timedelta(seconds=slot * PERIOD)
            for station in ("1", "2"):
                sid = f"{source}:{station}:temperature"
                orders[sid] += 1
                readings.append(
                    make_reading(
                        source,
                        station,
                        "temperature",
                        float(20.0 + rng.normal(0.0, 1.0)),
                        ts,
                        orders[sid],
                    )
                )

    settings = export_source(
        tmp_path / "five",
        source,
        readings,
        streaming_settings(source, skipped_types={source: "^ep_"}),
    )
    builder = LabelledWindows(settings, method="none", screen=None)
    streamer = BlockStreamBuilder(builder)
    plan = streamer.plan(source)

    assert len(plan.blocks) == 5
    assert plan.non_empty_blocks == (plan.blocks[0], plan.blocks[3], plan.blocks[4])

    keys = PreProcess("none").feature_keys()
    prepared = [streamer.prepare_block(plan, b) for b in plan.non_empty_blocks]
    parts = [
        streamer.build_block(
            plan,
            p,
            seed=0,
            kinds=(),
            process=process_window,
            feature_keys=keys,
            chunks=1,
            run=run_sequential,
        )
        for p in prepared
    ]
    streamed = concat_datasets(parts)

    raw = ParquetReadings(settings).raw(source)
    single_data = builder.finish(source, raw, PERIOD, EVERY_HOURS)
    single_built = builder.build(
        single_data, seed=0, kinds=(), process=process_window, feature_keys=keys
    )
    assert set(zip(streamed.sensor_id, streamed.window, strict=True)) == set(
        zip(single_built.sensor_id, single_built.window, strict=True)
    )
    # Block 3 windows preserved (injection also succeeds on zero-eligible blocks)
    b3_win = 3 * EVERY_HOURS * 3600 // int(WINDOW_SECONDS)
    assert b3_win in set(streamed.window.tolist())
    injected = concat_datasets(
        [
            streamer.build_block(
                plan,
                p,
                seed=0,
                kinds=("stuck",),
                process=process_window,
                feature_keys=keys,
                chunks=1,
                run=run_sequential,
            )
            for p in prepared
        ]
    )
    assert b3_win in set(injected.window.tolist())

    # All-ineligible source raises NoEligibleWindows (a ValueError)
    ineligible_readings: list[LabeledReading] = []
    for block_id in (0, 1):
        block_start = START + timedelta(hours=block_id * EVERY_HOURS)
        for slot in (0, 1):  # only 2 readings per window < min_samples=4
            ts = block_start + timedelta(seconds=slot * PERIOD)
            ineligible_readings.append(
                make_reading(
                    source, "1", "temperature", 20.0 + slot, ts, block_id * 2 + slot + 1
                )
            )
    bad_settings = export_source(
        tmp_path / "ineligible",
        source,
        ineligible_readings,
        streaming_settings(source, skipped_types={}),
    )
    with pytest.raises(NoEligibleWindows, match="no clean sensor-window"):
        BlockStreamBuilder(LabelledWindows(bad_settings, method="none")).plan(source)


def test_fast_sensors_even_count_median_across_blocks(tmp_path):
    source = "src"
    period = 60.0  # min_gap = 0.5 * 60.0 = 30.0
    every_hours = 72
    block_hours = 48
    b0 = START
    b1 = START + timedelta(hours=every_hours)

    readings: list[LabeledReading] = []
    # Sensor "drop": 4 diffs -> [10.0, 11.0 (below), 48.0 (above), inter-block >> 30]
    # (11.0 + 48.0) / 2 = 29.5 < 30.0 -> dropped
    for idx, dt in enumerate((0.0, 10.0)):
        readings.append(
            make_reading(
                source, "1", "temperature", 20.0, b0 + timedelta(seconds=dt), idx + 1
            )
        )
    for idx, dt in enumerate((0.0, 11.0, 59.0)):
        readings.append(
            make_reading(
                source, "1", "temperature", 20.0, b1 + timedelta(seconds=dt), idx + 3
            )
        )

    # Sensor "keep": 4 diffs -> [10.0, 11.0 (below), 49.0 (above), inter-block >> 30]
    # (11.0 + 49.0) / 2 = 30.0 >= 30.0 -> kept
    for idx, dt in enumerate((0.0, 10.0)):
        readings.append(
            make_reading(
                source, "2", "temperature", 21.0, b0 + timedelta(seconds=dt), idx + 1
            )
        )
    for idx, dt in enumerate((0.0, 11.0, 60.0)):
        readings.append(
            make_reading(
                source, "2", "temperature", 21.0, b1 + timedelta(seconds=dt), idx + 3
            )
        )

    # Normal slow sensor in both blocks so enough readings exist for windows
    for blk_idx, blk_start in enumerate((b0, b1)):
        for i in range(10):
            readings.append(
                make_reading(
                    source,
                    "3",
                    "temperature",
                    22.0 + i * 0.1,
                    blk_start + timedelta(seconds=i * 60.0),
                    blk_idx * 10 + i + 1,
                )
            )

    settings = export_source(
        tmp_path,
        source,
        readings,
        streaming_settings(
            source,
            every_hours=every_hours,
            block_hours=block_hours,
            sample_seconds=period,
            window_seconds=None,
            skipped_types={},
        ),
    )
    builder = LabelledWindows(settings, method="none")
    raw = ParquetReadings(settings).raw(source)
    expected_fast_idx = builder.fast_sensors(
        raw.time, raw.sensor, settings.injection.fast_sensor_share * period
    )
    expected_fast = frozenset(str(raw.sensor_id[i]) for i in expected_fast_idx)
    assert expected_fast == frozenset({f"{source}:1:temperature"})

    plan = BlockStreamBuilder(builder).plan(source)
    assert plan.fast_sensors == expected_fast
    assert f"{source}:2:temperature" in set(plan.sensors.sensor_id.tolist())


def test_type_with_zero_clean_training_windows_after_screening(tmp_path, capture_logs):
    source = "src"
    rng = np.random.default_rng(9)
    readings: list[LabeledReading] = []
    orders: defaultdict[str, int] = defaultdict(int)

    for block_id in range(4):
        block_start = START + timedelta(hours=block_id * EVERY_HOURS)
        for slot in range(SLOTS_PER_BLOCK):
            ts = block_start + timedelta(seconds=slot * PERIOD)
            for station in ("1", "2"):
                # Normal temperature sensor
                sid = f"{source}:{station}:temperature"
                orders[sid] += 1
                readings.append(
                    make_reading(
                        source,
                        station,
                        "temperature",
                        float(20.0 + rng.normal(0.0, 1.0)),
                        ts,
                        orders[sid],
                    )
                )
                # Ranged type whose every training window (blocks 0..2) is flat-lined
                sid2 = f"{source}:{station}:flat_ranged"
                orders[sid2] += 1
                val2 = 50.0 if block_id < 3 else float(50.0 + rng.normal(0.0, 2.0))
                readings.append(
                    make_reading(
                        source,
                        station,
                        "flat_ranged",
                        val2,
                        ts,
                        orders[sid2],
                        lower_range=0.0,
                        upper_range=100.0,
                    )
                )

    settings = export_source(
        tmp_path,
        source,
        readings,
        streaming_settings(source, train_share=0.7, inject_share=0.5, skipped_types={}),
    )
    screen = screening_for_test()
    builder = LabelledWindows(settings, method="none", screen=screen)
    streamer = BlockStreamBuilder(builder)

    plan = streamer.plan(source)
    assert "flat_ranged" not in plan.stats.ranges
    assert "flat_ranged" not in plan.stats.spreads
    assert "temperature" in plan.stats.ranges

    capture_logs.clear()
    keys = PreProcess("none").feature_keys()
    parts = [
        streamer.build_block(
            plan,
            streamer.prepare_block(plan, block),
            seed=3,
            kinds=("stuck", "uniform"),
            process=process_window,
            feature_keys=keys,
            chunks=1,
            run=run_sequential,
        )
        for block in plan.non_empty_blocks
    ]
    dataset = concat_datasets(parts)
    warnings = [
        r
        for r in capture_logs.records
        if r.levelno == logging.WARNING
        and r.getMessage() == "Not injecting types with no clean training window"
    ]
    assert warnings
    assert any(r.types == ["flat_ranged"] for r in warnings)
    assert not dataset.label[dataset.sensor_type == "flat_ranged"].any()


def _run_streamed_seed(
    settings: DatasetSettings,
    source: str,
    keys: tuple[str, ...],
    seed: int,
) -> tuple[StreamPlan, WindowDataset]:
    builder = LabelledWindows(settings, method="none", screen=screening_for_test())
    streamer = BlockStreamBuilder(builder)
    plan = streamer.plan(source)
    parts = [
        streamer.build_block(
            plan,
            streamer.prepare_block(plan, block),
            seed=seed,
            kinds=("stuck", "drift", "uniform"),
            process=process_window,
            feature_keys=keys,
            chunks=2,
            run=run_sequential,
        )
        for block in plan.non_empty_blocks
    ]
    return plan, concat_datasets(parts)


def test_concat_datasets_preserves_global_window_numbers_and_reproducibility(tmp_path):
    source = "src"
    readings = build_four_block_readings(source)
    settings = export_source(
        tmp_path, source, readings, streaming_settings(source, presampled=(source,))
    )
    keys = PreProcess("none").feature_keys()

    plan_a, ds_a = _run_streamed_seed(settings, source, keys, 11)
    _, ds_b = _run_streamed_seed(settings, source, keys, 11)
    _, ds_diff = _run_streamed_seed(settings, source, keys, 12)

    for field in dataclasses.fields(ds_a):
        x, y = getattr(ds_a, field.name), getattr(ds_b, field.name)
        if isinstance(x, np.ndarray):
            np.testing.assert_array_equal(x, y, err_msg=field.name)
        else:
            assert x == y, field.name
    assert not np.array_equal(ds_a.kind, ds_diff.kind)

    # Global window numbers match slot // window_slots without offset shifting
    expected_block_windows = {
        int(
            (block.t_start - plan_a.global_start)
            // (plan_a.window_slots * plan_a.period)
        )
        + w
        for block in plan_a.non_empty_blocks
        for w in range(4)
    }
    assert set(ds_a.window.tolist()) == expected_block_windows


def test_concat_datasets_empty_raises_value_error():
    with pytest.raises(ValueError):
        concat_datasets([])


def test_plan_rejects_window_spanning_block_gap(tmp_path):
    source = "src"
    readings = build_four_block_readings(
        source, include_skipped=False, include_fast=False, include_discrete=False
    )
    # every_hours - block_hours = 1h = 3600s < window_seconds = 86400s
    settings = export_source(
        tmp_path,
        source,
        readings,
        streaming_settings(
            source,
            every_hours=97,
            block_hours=96,
            window_seconds=86400.0,
            skipped_types={},
        ),
    )
    streamer = BlockStreamBuilder(LabelledWindows(settings, method="none"))
    with pytest.raises(ValueError, match="gap"):
        streamer.plan(source)


def test_models_export_and_sensor_gap_stats_frozen():
    stats = SensorGapStats(
        below=1, total=2, max_below=10.0, min_at_or_above=40.0, last_time=100.0
    )
    with pytest.raises(AttributeError):
        stats.below = 2  # type: ignore[misc]


def test_straddling_step_bucket_recompute_and_screened_outlier_parity(tmp_path):
    source = "src"
    readings: list[LabeledReading] = []
    orders: defaultdict[str, int] = defaultdict(int)
    # Station 1: abs_max=1e9 (threshold=1.0); gaps 1.0 and 1.5 both lie in
    # log2 bucket exp=0 [1.0, 2.0), forcing straddling recompute -> 1.5.
    # Station 2: step=1.0 across clean windows, plus a gross_range outlier (1e12) in a
    # window screened out by QARTOD so post-screen abs_max remains ~25.0 -> step=1.0.
    for block_id in range(2):
        block_start = START + timedelta(hours=block_id * EVERY_HOURS)
        for slot in range(SLOTS_PER_BLOCK):
            ts = block_start + timedelta(seconds=slot * PERIOD)
            if block_id == 0 and slot < 48:
                val1 = [0.0, 1.0, 2.5, 1e9][slot % 4]
            else:
                val1 = 10.0 * (slot % 3)
            sid1 = f"{source}:1:temperature"
            orders[sid1] += 1
            readings.append(
                make_reading(source, "1", "temperature", val1, ts, orders[sid1])
            )

            sid2 = f"{source}:2:humidity"
            orders[sid2] += 1
            if block_id == 0 and slot < 48:
                val2 = 1e12 if slot == 10 else float(20 + (slot % 5))
            else:
                val2 = float(20 + (slot % 5))
            readings.append(
                make_reading(
                    source,
                    "2",
                    "humidity",
                    val2,
                    ts,
                    orders[sid2],
                    lower_range=0.0,
                    upper_range=100.0,
                )
            )

    settings = export_source(
        tmp_path, source, readings, streaming_settings(source, skipped_types={})
    )
    screen = CleanScreen(
        ScreeningSettings(
            gross_range={"humidity": (0.0, 100.0)},
            spike={},
            rate_of_change={},
            flat_line={},
        )
    )
    builder = LabelledWindows(settings, method="none", screen=screen)
    raw = ParquetReadings(settings).raw(source)
    single_data = builder.finish(source, raw, PERIOD, EVERY_HOURS)
    _, _, single_stats, _ = builder.screened(single_data)

    plan = BlockStreamBuilder(builder).plan(source)
    assert_same_stats(plan.stats, single_stats)
    idx1 = int(np.flatnonzero(plan.sensors.sensor_id == f"{source}:1:temperature")[0])
    idx2 = int(np.flatnonzero(plan.sensors.sensor_id == f"{source}:2:humidity")[0])
    assert plan.stats.sensor_step[idx1] == pytest.approx(1.5)
    assert plan.stats.sensor_step[idx2] == pytest.approx(1.0)


def test_empty_all_skipped_and_all_fast_sources_raise_without_logging(
    tmp_path, capture_logs
):
    source = "src"

    # 1. Empty Parquet (verified_parts passes, block_bounds returns [])
    seed_readings = build_four_block_readings(
        source, include_skipped=False, include_fast=False, include_discrete=False
    )[:10]
    empty_settings = export_source(
        tmp_path / "empty",
        source,
        seed_readings,
        streaming_settings(source, skipped_types={}),
    )
    part_path = tmp_path / "empty" / source / "part-00000.parquet"
    pl.read_parquet(part_path).head(0).write_parquet(part_path)
    manifest_path = tmp_path / "empty" / "manifest.json"
    manifest_path.write_text(
        manifest_path.read_text(encoding="utf-8").replace('"rows": 10', '"rows": 0'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="no reading \\(empty source"):
        BlockStreamBuilder(LabelledWindows(empty_settings, method="none")).plan(source)

    # 1b. Readings only outside sampled hours (even matching skipped_types)
    outside_only = [
        make_reading(
            source,
            "1",
            "ep_uptime",
            float(i),
            START + timedelta(hours=BLOCK_HOURS + i),
            i + 1,
        )
        for i in range(5)
    ]
    outside_settings = export_source(
        tmp_path / "outside",
        source,
        outside_only,
        streaming_settings(source, skipped_types={source: "^ep_"}),
    )
    capture_logs.clear()
    with pytest.raises(ValueError, match="no reading \\(empty source"):
        BlockStreamBuilder(LabelledWindows(outside_settings, method="none")).plan(
            source
        )
    assert not [
        r for r in capture_logs.records if r.getMessage() == "Skipped sensor types"
    ]

    # 2. All skipped -> raises without logging "Skipped sensor types"
    skipped_only = [
        make_reading(
            source,
            "1",
            "ep_uptime",
            float(i),
            START + timedelta(seconds=i * PERIOD),
            i + 1,
        )
        for i in range(10)
    ]
    skip_settings = export_source(
        tmp_path / "all_skip",
        source,
        skipped_only,
        streaming_settings(source, skipped_types={source: "^ep_"}),
    )
    capture_logs.clear()
    with pytest.raises(ValueError, match="no reading left after skipping"):
        BlockStreamBuilder(LabelledWindows(skip_settings, method="none")).plan(source)
    assert not [
        r for r in capture_logs.records if r.getMessage() == "Skipped sensor types"
    ]

    # 3. All fast -> raises without logging "Dropped sensors faster..."
    fast_only = [
        make_reading(
            source,
            "1",
            "temperature",
            20.0 + i * 0.1,
            START + timedelta(seconds=i * 60.0),
            i + 1,
        )
        for i in range(20)
    ]
    fast_settings = export_source(
        tmp_path / "all_fast",
        source,
        fast_only,
        streaming_settings(source, skipped_types={}),
    )
    capture_logs.clear()
    with pytest.raises(ValueError, match="no reading left after dropping fast sensors"):
        BlockStreamBuilder(LabelledWindows(fast_settings, method="none")).plan(source)
    assert not [
        r
        for r in capture_logs.records
        if r.getMessage() == "Dropped sensors faster than their source's sample period"
    ]


def test_train_share_zero_gives_late_split_none_and_builds_cleanly(tmp_path):
    source = "src"
    readings = build_four_block_readings(
        source, include_skipped=False, include_fast=False, flat_line_window=False
    )
    settings = export_source(
        tmp_path,
        source,
        readings,
        streaming_settings(source, train_share=0.0, skipped_types={}),
    )
    builder = LabelledWindows(settings, method="none", screen=None)
    streamer = BlockStreamBuilder(builder)
    plan = streamer.plan(source)
    assert plan.late_split is None
    assert plan.train_dirty == {}
    keys = PreProcess("none").feature_keys()
    parts = [
        streamer.build_block(
            plan,
            streamer.prepare_block(plan, b),
            seed=0,
            kinds=("stuck",),
            process=process_window,
            feature_keys=keys,
            chunks=1,
            run=run_sequential,
        )
        for b in plan.non_empty_blocks
    ]
    dataset = concat_datasets(parts)
    assert not dataset.train.any()
    assert not dataset.late.any()
    assert not dataset.label.any()


def test_prepare_block_presampled_empty_block_raises_value_error(tmp_path):
    source = "src"
    readings = build_four_block_readings(
        source, include_skipped=False, include_fast=False, include_discrete=False
    )
    b1_start = START + timedelta(hours=EVERY_HOURS)
    b1_end = b1_start + timedelta(hours=BLOCK_HOURS)
    readings = [r for r in readings if not (b1_start <= r.sensor.timestamp < b1_end)]
    settings = export_source(
        tmp_path,
        source,
        readings,
        streaming_settings(source, presampled=(source,), skipped_types={}),
    )
    streamer = BlockStreamBuilder(LabelledWindows(settings, method="none"))
    plan = streamer.plan(source)
    assert len(plan.blocks) == 4
    assert plan.blocks[1] not in plan.non_empty_blocks
    with pytest.raises(ValueError, match="block has no kept readings"):
        streamer.prepare_block(plan, plan.blocks[1])
