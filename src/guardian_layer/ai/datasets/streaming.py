"""Two-pass block-streaming dataset builder for large Parquet sources (#186).

Pass 1 scans projected columns block-by-block to determine fast sensors, global
start timestamp, natural sensor ranking, train/validation cuts, QARTOD screening,
and training statistics without materializing the full source in memory.
Pass 2 prepares and builds one sampled block at a time, preserving global window
numbers so ``concat_datasets`` joins block outputs with zero offset shifts.
"""

import dataclasses
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from guardian_layer.ai.datasets.exceptions import NoEligibleWindows
from guardian_layer.ai.datasets.injection import window_spread
from guardian_layer.ai.datasets.parquet.reader import (
    ParquetReadings,
    pop_float_column,
    scan_parts,
)
from guardian_layer.ai.datasets.windows import (
    ChunkRunner,
    LabelledWindows,
    natural_key,
    station_of,
)
from guardian_layer.models.dataset import Process
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import (
    Anomalies,
    BlockBounds,
    BoolArray,
    CutsPassResult,
    FloatArray,
    IntArray,
    MetadataPassResult,
    PreparedBlock,
    ReadInfo,
    ReadingColumns,
    SensorGapStats,
    SensorMeta,
    SensorTable,
    SourceReadings,
    StatsAccumulator,
    StreamPlan,
    TimeCuts,
    TrainingStats,
    WindowDataset,
    WindowGroups,
)

logger = get_logger(__name__)


def _new_stats_accumulator(n_sensors: int) -> StatsAccumulator:
    return StatsAccumulator(
        seen_types={},
        type_varied={},
        sensor_varied={},
        type_min={},
        type_max={},
        abs_max=np.zeros(n_sensors, dtype=np.float64),
        step_buckets=[{} for _ in range(n_sensors)],
        exact_step=np.zeros(n_sensors, dtype=np.float64),
    )


def _pop_labels(frame: pl.DataFrame) -> npt.NDArray[np.int8]:
    """Pop the Parquet label column into int8 Anomalies indices (-1 = none)."""
    label_index = {label.value: index for index, label in enumerate(Anomalies)}
    return (
        frame.drop_in_place("label")
        .replace_strict(label_index, return_dtype=pl.Int8)
        .fill_null(-1)
        .to_numpy()
        .astype(np.int8, copy=False)
    )


def _station_ranks(sensors: SensorTable) -> IntArray:
    """Per-sensor station order index matching LabelledWindows.assemble."""
    stations = sensors.station.tolist()
    rank_map = {name: idx for idx, name in enumerate(dict.fromkeys(stations))}
    return np.array([rank_map[name] for name in stations], dtype=np.int64)


def _read_info(
    source: str,
    global_start: float,
    period: float,
    every_hours: int,
    block_hours: int,
) -> ReadInfo:
    return ReadInfo(
        source=np.array(source, dtype=np.str_),
        start=np.array(global_start, dtype=np.float64),
        sample_seconds=np.array(period, dtype=np.float64),
        every_hours=np.array(every_hours, dtype=np.int64),
        block_hours=np.array(block_hours, dtype=np.int64),
        label_names=np.array([label.value for label in Anomalies], dtype=np.str_),
    )


def _update_gap_stats(
    prev: SensorGapStats | None,
    sorted_times: FloatArray,
    block_first: float,
    block_last: float,
    min_gap: float,
) -> SensorGapStats:
    """Update a sensor's running gap counts and boundary values over one block."""
    diffs = np.diff(sorted_times)
    if prev is not None:
        inter = np.array([block_first - prev.last_time], dtype=np.float64)
        diffs = np.concatenate((inter, diffs)) if len(diffs) else inter
    below_mask = diffs < min_gap
    below = (prev.below if prev is not None else 0) + int(below_mask.sum())
    total = (prev.total if prev is not None else 0) + len(diffs)
    max_below = prev.max_below if prev is not None else float("-inf")
    if below_mask.any():
        max_below = max(max_below, float(diffs[below_mask].max()))
    above_mask = ~below_mask
    min_at_or_above = prev.min_at_or_above if prev is not None else float("inf")
    if above_mask.any():
        min_at_or_above = min(min_at_or_above, float(diffs[above_mask].min()))
    return SensorGapStats(
        below=below,
        total=total,
        max_below=max_below,
        min_at_or_above=min_at_or_above,
        last_time=block_last,
    )


def _is_fast_sensor(stats: SensorGapStats, min_gap: float) -> bool:
    """True when the exact global median diff is strictly below min_gap."""
    if stats.total <= 0:
        return False
    if stats.below * 2 > stats.total:
        return True
    return (
        stats.total % 2 == 0
        and stats.below * 2 == stats.total
        and (stats.max_below + stats.min_at_or_above) / 2 < min_gap
    )


def _group_eligibility(
    window: IntArray,
    sensor: IntArray,
    label: npt.NDArray[np.int8],
    event: BoolArray,
    n_sensors: int,
    min_samples: int,
) -> tuple[IntArray, IntArray, BoolArray]:
    """Compute per-(window, sensor) window numbers, sensor indices, and eligibility."""
    keys = window * n_sensors + sensor
    order = np.argsort(keys, kind="stable")
    starts = np.concatenate(([0], np.flatnonzero(np.diff(keys[order])) + 1))
    group_window = window[order[starts]]
    group_sensor = sensor[order[starts]]
    real = np.logical_or.reduceat(label[order] >= 0, starts)
    event_flag = np.logical_or.reduceat(event[order], starts) & ~real
    clean = ~real & ~event_flag
    sizes = np.diff(np.concatenate((starts, [len(order)])))
    return group_window, group_sensor, clean & (sizes >= min_samples)


def _recount_packet_orders(
    frame: pl.DataFrame, packet_offsets: dict[str, int]
) -> pl.DataFrame:
    """Recount presampled packet_order in file order without mutating buffers."""
    return frame.with_columns(
        packet_order=(
            pl.int_range(1, pl.len() + 1, dtype=pl.Int64).over("sensor_id")
            + pl.col("sensor_id").replace_strict(
                packet_offsets, default=0, return_dtype=pl.Int64
            )
        )
    )


def _pop_optional_columns(
    frame: pl.DataFrame, rows: IntArray, *, lightweight: bool
) -> tuple[IntArray, FloatArray, FloatArray]:
    """Pop sorted (packet_order, lat, lon), or allocate placeholders for Pass 1b."""
    n = len(rows)
    if lightweight:
        return (
            np.zeros(n, dtype=np.int64),
            np.full(n, math.nan, dtype=np.float64),
            np.full(n, math.nan, dtype=np.float64),
        )
    packet_order = (
        frame.drop_in_place("packet_order")
        .to_numpy()
        .astype(np.int64, copy=False)[rows]
    )
    lat = pop_float_column(frame, "lat")[rows]
    lon = pop_float_column(frame, "lon")[rows]
    return packet_order, lat, lon


def _frame_to_source_readings(
    frame: pl.DataFrame,
    source: str,
    period: float,
    every_hours: int,
    block_hours: int,
    global_start: float,
    sensors: SensorTable,
    sensor_rank: dict[str, int],
    fast_sensors: frozenset[str],
    row_station: IntArray,
    *,
    lightweight: bool,
    packet_offsets: dict[str, int] | None = None,
) -> SourceReadings:
    """Convert one block's Polars DataFrame into sorted SourceReadings."""
    if fast_sensors and frame.height > 0:
        frame = frame.filter(~pl.col("sensor_id").is_in(list(fast_sensors)))
    if frame.height == 0:
        raise ValueError(f"{source}: block has no kept readings")
    if not lightweight and packet_offsets is not None:
        frame = _recount_packet_orders(frame, packet_offsets)
    sensor = (
        frame.drop_in_place("sensor_id")
        .replace_strict(sensor_rank, return_dtype=pl.Int64)
        .to_numpy()
        .astype(np.int64, copy=False)
    )
    times = pop_float_column(frame, "timestamp")
    slot = np.round((times - global_start) / period).astype(np.int64)
    rows = np.lexsort((np.arange(len(times)), times, row_station[sensor], slot))
    del times
    slot = slot[rows]
    sensor = sensor[rows]
    value = pop_float_column(frame, "value")[rows]
    label = _pop_labels(frame)[rows]
    event = frame.drop_in_place("event").to_numpy().astype(np.bool_, copy=False)[rows]
    packet_order, lat, lon = _pop_optional_columns(frame, rows, lightweight=lightweight)
    del rows
    return SourceReadings(
        readings=ReadingColumns(
            slot=slot,
            value=value,
            packet_order=packet_order,
            lat=lat,
            lon=lon,
            label=label,
            event=event,
            sensor=sensor,
        ),
        sensors=sensors,
        info=_read_info(source, global_start, period, every_hours, block_hours),
    )


def _block_source_readings(
    meta: MetadataPassResult,
    block_hours: int,
    row_station: IntArray,
    frame: pl.DataFrame,
) -> SourceReadings:
    """Build a lightweight sorted SourceReadings for Pass 1b."""
    return _frame_to_source_readings(
        frame,
        meta.source,
        meta.period,
        meta.every_hours,
        block_hours,
        meta.global_start,
        meta.sensors,
        meta.sensor_rank,
        meta.fast_sensors,
        row_station,
        lightweight=True,
    )


def _record_sensor_gaps(
    acc: StatsAccumulator,
    sensor: int,
    chunks: list[FloatArray],
    global_abs_max: FloatArray | None,
) -> None:
    """Update abs_max and intra-block value gaps for one sensor."""
    joined = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
    distinct = np.unique(joined)
    sensor_abs_max = float(np.abs(distinct[[0, -1]]).max())
    if sensor_abs_max > float(acc.abs_max[sensor]):
        acc.abs_max[sensor] = sensor_abs_max
    gaps = np.diff(distinct)
    gaps = gaps[gaps > 0]
    if not len(gaps):
        return
    if global_abs_max is not None:
        kept = gaps[gaps > 1e-9 * float(global_abs_max[sensor])]
        if len(kept):
            best = float(kept.min())
            cur = float(acc.exact_step[sensor])
            if cur == 0.0 or best < cur:
                acc.exact_step[sensor] = best
        return
    buckets = acc.step_buckets[sensor]
    exps = np.floor(np.log2(gaps)).astype(np.int64)
    for exp in np.unique(exps).tolist():
        exp_gaps = gaps[exps == exp]
        bmin, bmax = float(exp_gaps.min()), float(exp_gaps.max())
        if exp in buckets:
            old_min, old_max = buckets[exp]
            buckets[exp] = (min(old_min, bmin), max(old_max, bmax))
        else:
            buckets[exp] = (bmin, bmax)


def _accumulate_stats(
    acc: StatsAccumulator,
    data: SourceReadings,
    groups: WindowGroups,
    mask: BoolArray,
    min_samples: int,
    global_abs_max: FloatArray | None = None,
) -> None:
    """Accumulate within-window training stats from one block's masked groups."""
    by_sensor_vals: dict[int, list[FloatArray]] = {}
    for g in np.flatnonzero(mask):
        vals = data.readings.value[groups.groups[g]]
        kind = str(groups.group_type[g])
        sensor = int(groups.group_sensor[g])
        acc.seen_types[kind] = None
        vmin, vmax = float(vals.min()), float(vals.max())
        if kind in acc.type_min:
            acc.type_min[kind] = min(acc.type_min[kind], vmin)
            acc.type_max[kind] = max(acc.type_max[kind], vmax)
        else:
            acc.type_min[kind] = vmin
            acc.type_max[kind] = vmax
        if len(vals) >= min_samples:
            spread = window_spread(vals)
            if spread > 0:
                acc.type_varied.setdefault(kind, []).append(spread)
                acc.sensor_varied.setdefault(sensor, []).append(spread)
        by_sensor_vals.setdefault(sensor, []).append(vals)

    for sensor, chunks in by_sensor_vals.items():
        _record_sensor_gaps(acc, sensor, chunks, global_abs_max)


def _resolve_bucket_steps(
    acc: StatsAccumulator,
) -> tuple[FloatArray, list[int]]:
    """Resolve log2 gap buckets against abs_max; return (steps, straddling_sensors)."""
    n_sensors = len(acc.abs_max)
    step = np.zeros(n_sensors, dtype=np.float64)
    straddling: list[int] = []
    for sensor in range(n_sensors):
        buckets = acc.step_buckets[sensor]
        if not buckets:
            continue
        threshold = 1e-9 * float(acc.abs_max[sensor])
        for exp in sorted(buckets):
            bmin, bmax = buckets[exp]
            if bmax <= threshold:
                continue
            if bmin <= threshold:
                straddling.append(sensor)
            else:
                step[sensor] = bmin
            break
    return step, straddling


def _finalize_type_spreads(acc: StatsAccumulator) -> dict[str, float]:
    """Compute per-type median within-window spread and warn on flat types."""
    spreads: dict[str, float] = {}
    flat: list[str] = []
    for kind in acc.seen_types:
        varied = acc.type_varied.get(kind)
        if varied:
            spreads[kind] = float(np.median(varied))
        else:
            spreads[kind] = 0.0
            flat.append(kind)
    if flat:
        logger.warning(
            "Types without a spread: their spread-sized faults change nothing",
            types=sorted(flat),
        )
    logger.debug("Training statistics", spreads=spreads)
    return spreads


def _finalize_type_ranges(
    acc: StatsAccumulator, sensors: SensorTable
) -> dict[str, tuple[float, float]]:
    """Resolve metadata or observed training (min, max) for types seen in training."""
    ranges: dict[str, tuple[float, float]] = {}
    for kind in acc.seen_types:
        known = (
            (sensors.sensor_type == kind)
            & np.isfinite(sensors.lower_range)
            & np.isfinite(sensors.upper_range)
        )
        if known.any():
            first = int(np.flatnonzero(known)[0])
            ranges[kind] = (
                float(sensors.lower_range[first]),
                float(sensors.upper_range[first]),
            )
        else:
            ranges[kind] = (acc.type_min[kind], acc.type_max[kind])
    return ranges


def _finalize_sensor_spreads(
    acc: StatsAccumulator,
    sensors: SensorTable,
    spreads: dict[str, float],
    min_spread_windows: int,
) -> tuple[FloatArray, BoolArray]:
    """Compute per-sensor spread (own when enough varied windows, else type spread)."""
    types = sensors.sensor_type
    spread = np.array([spreads.get(str(name), 0.0) for name in types], dtype=np.float64)
    own = np.zeros(len(types), dtype=np.bool_)
    for sensor, varied in acc.sensor_varied.items():
        if len(varied) >= min_spread_windows:
            spread[sensor] = float(np.median(varied))
            own[sensor] = True
    return spread, own


def _finalize_stats(
    acc: StatsAccumulator,
    sensors: SensorTable,
    min_spread_windows: int,
    step_override: FloatArray | None = None,
) -> TrainingStats:
    """Assemble global TrainingStats from accumulated per-block training stats."""
    spreads = _finalize_type_spreads(acc)
    ranges = _finalize_type_ranges(acc, sensors)
    spread, own = _finalize_sensor_spreads(acc, sensors, spreads, min_spread_windows)
    step = (acc.exact_step if step_override is None else step_override).copy()
    types = sensors.sensor_type
    for name in np.unique(types):
        known_steps = step[(types == name) & (step > 0)]
        if len(known_steps):
            step[(types == name) & (step == 0)] = known_steps.min()
    sized = np.maximum(spread, step)
    screened = np.where(spread > 0, sized, 0.0)
    return TrainingStats(
        spreads=spreads,
        ranges=ranges,
        sensor_spread=sized,
        sensor_step=step,
        own_spread=own,
        screen_spread=screened,
    )


def _count_skipped_in_block(
    base_scan: pl.LazyFrame, block: BlockBounds, pattern: str
) -> tuple[list[str], int]:
    """Count skipped sensor IDs and rows inside one footer-pruned block."""
    skipped_frame = (
        base_scan.filter(
            (pl.col("timestamp") >= block.t_start)
            & (pl.col("timestamp") < block.t_end)
            & pl.col("type").str.contains(pattern)
        )
        .group_by("sensor_id")
        .len()
        .collect()
    )
    if skipped_frame.height == 0:
        return [], 0
    return skipped_frame["sensor_id"].to_list(), int(skipped_frame["len"].sum())


def _record_block_meta(
    frame: pl.DataFrame, seen_meta: dict[str, SensorMeta]
) -> list[str]:
    """Extract first-seen per-sensor metadata from one block and drop meta columns."""
    per_sensor = frame.select(
        "sensor_id", "cluster_id", "unit", "type", "lower_range", "upper_range"
    ).unique(subset=["sensor_id"], keep="first", maintain_order=True)
    for name in ("cluster_id", "unit", "type", "lower_range", "upper_range"):
        frame.drop_in_place(name)
    block_sids = per_sensor["sensor_id"].to_list()
    clusters = per_sensor["cluster_id"].to_list()
    units = per_sensor["unit"].to_list()
    types = per_sensor["type"].to_list()
    lowers = pop_float_column(per_sensor, "lower_range")
    uppers = pop_float_column(per_sensor, "upper_range")
    for idx, sid in enumerate(block_sids):
        if sid not in seen_meta:
            seen_meta[sid] = SensorMeta(
                cluster_id=clusters[idx],
                unit=units[idx],
                sensor_type=types[idx],
                lower_range=float(lowers[idx]),
                upper_range=float(uppers[idx]),
            )
    return block_sids


def _record_block_gaps(
    frame: pl.DataFrame,
    block_sids: list[str],
    first_timestamp: dict[str, float],
    gap_stats: dict[str, SensorGapStats],
    cumulative_packets: dict[str, int],
    min_gap: float,
    *,
    presampled: bool,
) -> dict[str, int]:
    """Update per-sensor gap stats, first timestamp, and presampled packet offsets."""
    sensor_codes = (
        frame.drop_in_place("sensor_id")
        .replace_strict(block_sids, list(range(len(block_sids))), return_dtype=pl.Int64)
        .to_numpy()
        .astype(np.int64, copy=False)
    )
    times = pop_float_column(frame, "timestamp")
    order = np.lexsort((times, sensor_codes))
    bounds = np.flatnonzero(np.diff(sensor_codes[order])) + 1
    block_offsets: dict[str, int] = {}
    for rows in np.split(order, bounds):
        sid = block_sids[int(sensor_codes[rows[0]])]
        sorted_times = times[rows]
        block_first, block_last = float(sorted_times[0]), float(sorted_times[-1])
        if sid not in first_timestamp or block_first < first_timestamp[sid]:
            first_timestamp[sid] = block_first
        if presampled:
            prev_count = cumulative_packets.get(sid, 0)
            block_offsets[sid] = prev_count
            cumulative_packets[sid] = prev_count + len(rows)
        gap_stats[sid] = _update_gap_stats(
            gap_stats.get(sid), sorted_times, block_first, block_last, min_gap
        )
    return block_offsets


def _build_sensor_table(
    seen_meta: dict[str, SensorMeta], alive: list[str]
) -> tuple[SensorTable, dict[str, int]]:
    """Build globally ranked SensorTable and sensor_id -> rank mapping."""
    type_rank = {
        kind: rank
        for rank, kind in enumerate(
            dict.fromkeys(seen_meta[sid].sensor_type for sid in alive)
        )
    }
    ordered = sorted(
        (
            natural_key(station_of(sid, seen_meta[sid].sensor_type)),
            type_rank[seen_meta[sid].sensor_type],
            idx,
        )
        for idx, sid in enumerate(alive)
    )
    ranked_ids = [alive[idx] for *_, idx in ordered]
    sensor_rank = {sid: rank for rank, sid in enumerate(ranked_ids)}
    sensors = SensorTable(
        sensor_id=np.array(ranked_ids, dtype=np.str_),
        cluster_id=np.array(
            [seen_meta[sid].cluster_id for sid in ranked_ids], dtype=np.str_
        ),
        unit=np.array([seen_meta[sid].unit for sid in ranked_ids], dtype=np.str_),
        sensor_type=np.array(
            [seen_meta[sid].sensor_type for sid in ranked_ids], dtype=np.str_
        ),
        station=np.array(
            [station_of(sid, seen_meta[sid].sensor_type) for sid in ranked_ids],
            dtype=np.str_,
        ),
        lower_range=np.array(
            [seen_meta[sid].lower_range for sid in ranked_ids], dtype=np.float64
        ),
        upper_range=np.array(
            [seen_meta[sid].upper_range for sid in ranked_ids], dtype=np.float64
        ),
    )
    return sensors, sensor_rank


def _block_time_cuts(
    groups: WindowGroups, train_split: float, late_split: float | None
) -> TimeCuts:
    """Apply global train/validation thresholds to one block's WindowGroups."""
    train = groups.group_window * groups.window_slots < train_split
    late = (
        np.zeros_like(train)
        if late_split is None
        else train & (groups.group_window >= late_split)
    )
    return TimeCuts(train, late)


def concat_datasets(parts: Sequence[WindowDataset]) -> WindowDataset:
    """Concatenate block WindowDatasets preserving global ``window`` numbers."""
    if not parts:
        raise ValueError("concat_datasets requires at least one WindowDataset")
    array_fields = [
        field.name
        for field in dataclasses.fields(WindowDataset)
        if field.name != "spreads"
    ]
    return WindowDataset(
        **{
            name: np.concatenate([getattr(part, name) for part in parts], axis=0)
            for name in array_fields
        },
        spreads=parts[0].spreads,
    )


class BlockStreamBuilder:
    """Two-pass block-streaming counterpart to LabelledWindows for Parquet sources."""

    def __init__(
        self,
        builder: LabelledWindows,
        reader: ParquetReadings | None = None,
    ) -> None:
        self.builder = builder
        self.reader = reader or ParquetReadings(builder.settings)

    def plan(self, source: str) -> StreamPlan:
        """Run Pass 1 (1a-i metadata, 1a-ii time cuts, 1b training stats + screen)."""
        parts, _ = self.reader.verified_parts(source)
        meta = self._pass_metadata(source, parts)
        cuts = self._pass_cuts(source, parts, meta)
        stats, screen_spread, train_dirty = self._pass_training_stats(meta, cuts, parts)
        return StreamPlan(
            source=source,
            parts=parts,
            period=meta.period,
            every_hours=meta.every_hours,
            window_slots=meta.window_slots,
            global_start=meta.global_start,
            sensors=meta.sensors,
            sensor_rank=meta.sensor_rank,
            fast_sensors=meta.fast_sensors,
            blocks=meta.blocks,
            non_empty_blocks=cuts.non_empty_blocks,
            train_split=cuts.train_split,
            late_split=cuts.late_split,
            screen_spread=screen_spread,
            stats=stats,
            train_dirty=train_dirty,
            packet_offsets=meta.packet_offsets,
        )

    def prepare_block(self, plan: StreamPlan, block: BlockBounds) -> PreparedBlock:
        """Read Pass 2's 8 columns for one block and attach groups, cuts, and screen."""
        columns = (
            "timestamp",
            "value",
            "lat",
            "lon",
            "sensor_id",
            "packet_order",
            "label",
            "event",
        )
        frame = self.reader.collect_block(
            plan.parts, plan.source, block, columns, warn_cap=False
        )
        offsets = (
            plan.packet_offsets.get(block.block_id, {})
            if plan.source in self.builder.settings.parquet.presampled
            else None
        )
        data = _frame_to_source_readings(
            frame,
            plan.source,
            plan.period,
            plan.every_hours,
            self.builder.settings.injection.block_hours,
            plan.global_start,
            plan.sensors,
            plan.sensor_rank,
            plan.fast_sensors,
            _station_ranks(plan.sensors),
            lightweight=False,
            packet_offsets=offsets,
        )
        groups = self.builder.window_groups(
            data, self.builder.min_samples, require_eligible=False
        )
        cuts = _block_time_cuts(groups, plan.train_split, plan.late_split)
        dirty = self._block_dirty(plan, block, data, groups)
        return PreparedBlock(
            block=block,
            data=data,
            groups=self.builder.without_dirty(groups, dirty),
            cuts=cuts,
            dirty=dirty,
        )

    def _block_dirty(
        self,
        plan: StreamPlan,
        block: BlockBounds,
        data: SourceReadings,
        groups: WindowGroups,
    ) -> BoolArray:
        """Reuse Pass 1b dirty flags when cached, else screen once if enabled."""
        if block.block_id in plan.train_dirty:
            return plan.train_dirty[block.block_id]
        if self.builder.screen is not None:
            return groups.clean & self.builder.screen(data, groups, plan.screen_spread)
        return np.zeros(len(groups.groups), dtype=np.bool_)

    def build_block(
        self,
        plan: StreamPlan,
        prepared: PreparedBlock,
        seed: int,
        kinds: tuple[str, ...],
        process: Process,
        feature_keys: tuple[str, ...],
        chunks: int,
        run: ChunkRunner,
        trusted: bool = True,
    ) -> WindowDataset:
        """Inject faults, compute features, and assemble WindowDataset for one block."""
        values, kind, out_of_range, hidden = self.builder.inject_groups(
            prepared.data,
            prepared.groups,
            prepared.cuts,
            plan.stats,
            (seed, prepared.block.block_id),
            kinds,
        )
        rows, out = self.builder.window_features(
            prepared.data,
            prepared.groups,
            values,
            process,
            feature_keys,
            chunks,
            run,
            trusted,
        )
        return self.builder.assemble_dataset(
            prepared.data,
            prepared.groups,
            prepared.cuts,
            plan.stats,
            prepared.dirty,
            hidden,
            kind,
            out_of_range,
            rows,
            out,
            kinds,
            feature_keys,
        )

    def _validate_stream_bounds(self, source: str) -> tuple[float, int, int]:
        """Validate source streaming geometry before scanning blocks."""
        injection = self.builder.settings.injection
        if source not in injection.sample_seconds:
            self.builder.check_source(source)
        period = injection.sample_seconds[source]
        every_hours = injection.sample_every_hours.get(source, 1)
        block_hours = injection.block_hours
        window_slots = self.builder.slots_per_window(period)
        if every_hours <= block_hours:
            raise ValueError(
                f"{source}: block streaming requires every_hours ({every_hours}) > "
                f"block_hours ({block_hours})"
            )
        gap_seconds = (every_hours - block_hours) * 3600
        window_seconds = window_slots * period
        if gap_seconds < window_seconds:
            raise ValueError(
                f"{source}: gap between blocks ({gap_seconds}s) is shorter than one "
                f"window ({window_seconds}s)"
            )
        self.builder.check_source(source)
        return period, every_hours, window_slots

    def _finalize_skipped_and_fast(
        self,
        source: str,
        pattern: str | None,
        total_kept: int,
        skipped_sensor_ids: set[str],
        skipped_readings: int,
        seen_meta: dict[str, SensorMeta],
        gap_stats: dict[str, SensorGapStats],
        min_gap: float,
    ) -> frozenset[str]:
        """Validate non-empty source, log skipped types, and classify fast sensors."""
        if total_kept == 0:
            if skipped_readings > 0:
                raise ValueError(
                    f"{source}: no reading left after skipping the types {pattern}"
                )
            raise ValueError(
                f"{source}: no reading (empty source, or none in the sampled hours)"
            )
        if skipped_readings > 0:
            logger.info(
                "Skipped sensor types",
                source=source,
                sensors=len(skipped_sensor_ids),
                readings=skipped_readings,
            )
        fast_ids = [
            sid for sid in seen_meta if _is_fast_sensor(gap_stats[sid], min_gap)
        ]
        if len(fast_ids) == len(seen_meta):
            raise ValueError(
                f"{source}: no reading left after dropping fast sensors: {fast_ids}"
            )
        if fast_ids:
            logger.warning(
                "Dropped sensors faster than their source's sample period",
                source=source,
                sensors=fast_ids,
            )
        return frozenset(fast_ids)

    def _scan_metadata_blocks(
        self,
        source: str,
        parts: Path,
        blocks: tuple[BlockBounds, ...],
        pattern: str | None,
        min_gap: float,
        *,
        presampled: bool,
    ) -> tuple[
        dict[str, SensorMeta],
        dict[str, float],
        dict[str, SensorGapStats],
        dict[int, dict[str, int]],
        set[str],
        int,
        int,
    ]:
        """Scan all candidate blocks to gather first-seen metadata, gaps, and skips."""
        columns = (
            "timestamp",
            "sensor_id",
            "cluster_id",
            "unit",
            "type",
            "lower_range",
            "upper_range",
        )
        base_scan = scan_parts(parts) if pattern is not None else None
        seen_meta: dict[str, SensorMeta] = {}
        first_timestamp: dict[str, float] = {}
        gap_stats: dict[str, SensorGapStats] = {}
        cumulative_packets: dict[str, int] = {}
        packet_offsets: dict[int, dict[str, int]] = {}
        skipped_sensor_ids: set[str] = set()
        skipped_readings = 0
        total_kept = 0
        for block in blocks:
            if pattern is not None and base_scan is not None:
                sids, count = _count_skipped_in_block(base_scan, block, pattern)
                skipped_sensor_ids.update(sids)
                skipped_readings += count
            frame = self.reader.collect_block(
                parts, source, block, columns, warn_cap=True
            )
            if frame.height == 0:
                continue
            total_kept += frame.height
            block_sids = _record_block_meta(frame, seen_meta)
            offsets = _record_block_gaps(
                frame,
                block_sids,
                first_timestamp,
                gap_stats,
                cumulative_packets,
                min_gap,
                presampled=presampled,
            )
            del frame
            if presampled:
                packet_offsets[block.block_id] = offsets
        return (
            seen_meta,
            first_timestamp,
            gap_stats,
            packet_offsets,
            skipped_sensor_ids,
            skipped_readings,
            total_kept,
        )

    def _pass_metadata(self, source: str, parts: Path) -> MetadataPassResult:
        """Pass 1a-i: validate bounds, find fast sensors, global start, and rank."""
        period, every_hours, window_slots = self._validate_stream_bounds(source)
        blocks = tuple(self.reader.block_bounds(source, parts))
        injection = self.builder.settings.injection
        pattern = injection.skipped_types.get(source)
        presampled = source in self.builder.settings.parquet.presampled
        min_gap = injection.fast_sensor_share * period
        (
            seen_meta,
            first_timestamp,
            gap_stats,
            packet_offsets,
            skipped_sensor_ids,
            skipped_readings,
            total_kept,
        ) = self._scan_metadata_blocks(
            source, parts, blocks, pattern, min_gap, presampled=presampled
        )
        fast_set = self._finalize_skipped_and_fast(
            source,
            pattern,
            total_kept,
            skipped_sensor_ids,
            skipped_readings,
            seen_meta,
            gap_stats,
            min_gap,
        )
        alive = [sid for sid in seen_meta if sid not in fast_set]
        sensors, sensor_rank = _build_sensor_table(seen_meta, alive)
        return MetadataPassResult(
            source=source,
            period=period,
            every_hours=every_hours,
            window_slots=window_slots,
            global_start=min(first_timestamp[sid] for sid in alive),
            sensors=sensors,
            sensor_rank=sensor_rank,
            fast_sensors=fast_set,
            blocks=blocks,
            packet_offsets=packet_offsets,
        )

    def _scan_block_cuts(
        self,
        parts: Path,
        source: str,
        block: BlockBounds,
        meta: MetadataPassResult,
        station: IntArray,
        pair_count: int,
    ) -> tuple[IntArray, IntArray | None, IntArray | None] | None:
        """Scan one block for window eligibility; None when block has no kept rows."""
        columns = ("timestamp", "sensor_id", "label", "event")
        frame = self.reader.collect_block(parts, source, block, columns, warn_cap=False)
        if meta.fast_sensors and frame.height > 0:
            frame = frame.filter(~pl.col("sensor_id").is_in(list(meta.fast_sensors)))
        if frame.height == 0:
            return None
        times = pop_float_column(frame, "timestamp")
        sensor = (
            frame.drop_in_place("sensor_id")
            .replace_strict(meta.sensor_rank, return_dtype=pl.Int64)
            .to_numpy()
            .astype(np.int64, copy=False)
        )
        label = _pop_labels(frame)
        event = frame.drop_in_place("event").to_numpy().astype(np.bool_, copy=False)
        slot = np.round((times - meta.global_start) / meta.period).astype(np.int64)
        group_window, group_sensor, eligible = _group_eligibility(
            slot // meta.window_slots,
            sensor,
            label,
            event,
            len(meta.sensors.sensor_id),
            self.builder.min_samples,
        )
        all_wins = np.unique(group_window)
        if not eligible.any():
            return all_wins, None, None
        elig_win = group_window[eligible]
        pairs = np.unique(elig_win * pair_count + station[group_sensor[eligible]])
        return all_wins, pairs, elig_win

    def _pass_cuts(
        self, source: str, parts: Path, meta: MetadataPassResult
    ) -> CutsPassResult:
        """Pass 1a-ii: find non-empty blocks and exact global train/validation cuts."""
        _, station = np.unique(meta.sensors.station, return_inverse=True)
        pair_count = int(station.max()) + 1
        non_empty_blocks: list[BlockBounds] = []
        block_all_windows: list[tuple[BlockBounds, IntArray]] = []
        block_pair_list: list[IntArray] = []
        block_elig_windows: list[IntArray] = []

        for block in meta.blocks:
            scanned = self._scan_block_cuts(
                parts, source, block, meta, station, pair_count
            )
            if scanned is None:
                continue
            all_wins, pairs, elig_win = scanned
            non_empty_blocks.append(block)
            block_all_windows.append((block, all_wins))
            if pairs is not None and elig_win is not None:
                block_pair_list.append(pairs)
                block_elig_windows.append(elig_win)

        if not block_pair_list:
            raise NoEligibleWindows(
                f"{source}: no clean sensor-window with "
                f"{self.builder.min_samples}+ readings"
            )
        injection = self.builder.settings.injection
        all_pairs = np.unique(np.concatenate(block_pair_list))
        train_split = float(
            np.quantile(
                all_pairs // pair_count * meta.window_slots, injection.train_share
            )
        )
        all_elig = np.concatenate(block_elig_windows)
        train_wins = all_elig[all_elig * meta.window_slots < train_split]
        late_split = (
            float(np.quantile(train_wins, 1 - injection.validation_share))
            if len(train_wins)
            else None
        )
        train_blocks = tuple(
            block
            for block, wins in block_all_windows
            if bool((wins * meta.window_slots < train_split).any())
        )
        return CutsPassResult(
            non_empty_blocks=tuple(non_empty_blocks),
            train_blocks=train_blocks,
            train_split=train_split,
            late_split=late_split,
        )

    def _collect_train_pass(
        self,
        meta: MetadataPassResult,
        cuts: CutsPassResult,
        parts: Path,
        row_station: IntArray,
        screen_spread: FloatArray | None,
    ) -> tuple[StatsAccumulator, dict[int, BoolArray]]:
        """Accumulate training stats over train_blocks, optionally running screen."""
        columns = ("timestamp", "sensor_id", "value", "label", "event")
        min_samples = self.builder.min_samples
        block_hours = self.builder.settings.injection.block_hours
        acc = _new_stats_accumulator(len(meta.sensors.sensor_id))
        train_dirty: dict[int, BoolArray] = {}
        for block in cuts.train_blocks:
            frame = self.reader.collect_block(
                parts, meta.source, block, columns, warn_cap=False
            )
            block_data = _block_source_readings(meta, block_hours, row_station, frame)
            groups = self.builder.window_groups(
                block_data, min_samples, require_eligible=False
            )
            train = groups.group_window * groups.window_slots < cuts.train_split
            if screen_spread is not None and self.builder.screen is not None:
                dirty = groups.clean & self.builder.screen(
                    block_data, groups, screen_spread
                )
                train_dirty[block.block_id] = dirty
                mask = groups.clean & ~dirty & train
            else:
                mask = groups.clean & train
            _accumulate_stats(acc, block_data, groups, mask, min_samples)
        return acc, train_dirty

    def _resolve_stats(
        self,
        acc: StatsAccumulator,
        meta: MetadataPassResult,
        cuts: CutsPassResult,
        parts: Path,
        row_station: IntArray,
        train_dirty: dict[int, BoolArray] | None,
    ) -> TrainingStats:
        """Resolve log2 step buckets (recomputing straddling sensors) and finalize."""
        step, straddling = _resolve_bucket_steps(acc)
        if straddling:
            step = self._recompute_straddling_steps(
                meta,
                cuts,
                parts,
                row_station,
                straddling,
                acc.abs_max,
                step,
                train_dirty=train_dirty,
            )
        min_spread_windows = self.builder.settings.injection.min_spread_windows
        return _finalize_stats(
            acc, meta.sensors, min_spread_windows, step_override=step
        )

    def _pass_training_stats(
        self,
        meta: MetadataPassResult,
        cuts: CutsPassResult,
        parts: Path,
    ) -> tuple[TrainingStats, FloatArray, dict[int, BoolArray]]:
        """Pass 1b: compute pre-screen spreads, run QARTOD once, and finalize stats."""
        row_station = _station_ranks(meta.sensors)
        acc1, _ = self._collect_train_pass(
            meta, cuts, parts, row_station, screen_spread=None
        )
        initial_stats = self._resolve_stats(
            acc1, meta, cuts, parts, row_station, train_dirty=None
        )
        if self.builder.screen is None:
            return initial_stats, initial_stats.screen_spread, {}
        acc2, train_dirty = self._collect_train_pass(
            meta, cuts, parts, row_station, screen_spread=initial_stats.screen_spread
        )
        final_stats = self._resolve_stats(
            acc2, meta, cuts, parts, row_station, train_dirty=train_dirty
        )
        return final_stats, initial_stats.screen_spread, train_dirty

    def _recompute_straddling_steps(
        self,
        meta: MetadataPassResult,
        cuts: CutsPassResult,
        parts: Path,
        row_station: IntArray,
        straddling: list[int],
        global_abs_max: FloatArray,
        base_step: FloatArray,
        train_dirty: dict[int, BoolArray] | None,
    ) -> FloatArray:
        """Recompute exact smallest_step for sensors with a straddling log2 bucket."""
        columns = ("timestamp", "sensor_id", "value", "label", "event")
        min_samples = self.builder.min_samples
        block_hours = self.builder.settings.injection.block_hours
        target_ids = list(set(straddling))
        acc = _new_stats_accumulator(len(meta.sensors.sensor_id))
        for block in cuts.train_blocks:
            frame = self.reader.collect_block(
                parts, meta.source, block, columns, warn_cap=False
            )
            block_data = _block_source_readings(meta, block_hours, row_station, frame)
            groups = self.builder.window_groups(
                block_data, min_samples, require_eligible=False
            )
            mask = (
                groups.clean
                & (groups.group_window * groups.window_slots < cuts.train_split)
                & np.isin(groups.group_sensor, target_ids)
            )
            if train_dirty is not None:
                mask = mask & ~train_dirty[block.block_id]
            if mask.any():
                _accumulate_stats(
                    acc,
                    block_data,
                    groups,
                    mask,
                    min_samples,
                    global_abs_max=global_abs_max,
                )
        step = base_step.copy()
        for sensor in straddling:
            step[sensor] = acc.exact_step[sensor]
        return step
