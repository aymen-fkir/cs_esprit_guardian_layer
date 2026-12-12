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
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from guardian_layer.ai.datasets.injection import window_spread
from guardian_layer.ai.datasets.parquet.reader import (
    ParquetReadings,
    pop_float_column,
    scan_parts,
)
from guardian_layer.ai.datasets.windows import (
    ChunkRunner,
    LabelledWindows,
    NoEligibleWindows,
    natural_key,
    station_of,
)
from guardian_layer.models.dataset import Process
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import (
    Anomalies,
    BlockBounds,
    BoolArray,
    FloatArray,
    IntArray,
    PreparedBlock,
    ReadInfo,
    ReadingColumns,
    SensorGapStats,
    SensorTable,
    SourceReadings,
    StreamPlan,
    TimeCuts,
    TrainingStats,
    WindowDataset,
    WindowGroups,
)

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class _SensorMeta:
    """First-seen sensor metadata accumulated across blocks."""

    cluster_id: str
    unit: str
    sensor_type: str
    lower_range: float
    upper_range: float


@dataclass(slots=True)
class _StatsAccumulator:
    """Streaming accumulator for within-window training statistics."""

    seen_types: dict[str, None]
    type_varied: dict[str, list[float]]
    sensor_varied: dict[int, list[float]]
    type_min: dict[str, float]
    type_max: dict[str, float]
    abs_max: FloatArray
    step_buckets: list[dict[int, tuple[float, float]]]
    exact_step: FloatArray


@dataclass(frozen=True, slots=True)
class _MetadataPassResult:
    """Outputs of Pass 1a-i before cut scanning."""

    source: str
    period: float
    every_hours: int
    window_slots: int
    global_start: float
    sensors: SensorTable
    sensor_rank: dict[str, int]
    fast_sensors: frozenset[str]
    blocks: tuple[BlockBounds, ...]
    packet_offsets: dict[int, dict[str, int]]


@dataclass(frozen=True, slots=True)
class _CutsPassResult:
    """Outputs of Pass 1a-ii."""

    non_empty_blocks: tuple[BlockBounds, ...]
    train_blocks: tuple[BlockBounds, ...]
    train_split: float
    late_split: float | None


def _new_stats_accumulator(n_sensors: int) -> _StatsAccumulator:
    return _StatsAccumulator(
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
        # Recount packet_order in file order before sorting; creates a fresh column
        # instead of mutating zero-copy Polars buffers in place.
        frame = frame.with_columns(
            packet_order=(
                pl.int_range(1, pl.len() + 1, dtype=pl.Int64).over("sensor_id")
                + pl.col("sensor_id").replace_strict(
                    packet_offsets, default=0, return_dtype=pl.Int64
                )
            )
        )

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
    n = len(rows)

    slot = slot[rows]
    sensor = sensor[rows]
    value = pop_float_column(frame, "value")[rows]
    label = _pop_labels(frame)[rows]
    event = frame.drop_in_place("event").to_numpy().astype(np.bool_, copy=False)[rows]

    if lightweight:
        packet_order = np.zeros(n, dtype=np.int64)
        lat = np.full(n, math.nan, dtype=np.float64)
        lon = np.full(n, math.nan, dtype=np.float64)
    else:
        packet_order = (
            frame.drop_in_place("packet_order")
            .to_numpy()
            .astype(np.int64, copy=False)[rows]
        )
        lat = pop_float_column(frame, "lat")[rows]
        lon = pop_float_column(frame, "lon")[rows]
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
    meta: _MetadataPassResult,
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
    acc: _StatsAccumulator,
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
        bmin = float(exp_gaps.min())
        bmax = float(exp_gaps.max())
        if exp in buckets:
            old_min, old_max = buckets[exp]
            buckets[exp] = (min(old_min, bmin), max(old_max, bmax))
        else:
            buckets[exp] = (bmin, bmax)


def _accumulate_stats(
    acc: _StatsAccumulator,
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
        vmin = float(vals.min())
        vmax = float(vals.max())
        if kind in acc.type_min:
            if vmin < acc.type_min[kind]:
                acc.type_min[kind] = vmin
            if vmax > acc.type_max[kind]:
                acc.type_max[kind] = vmax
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
    acc: _StatsAccumulator,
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


def _finalize_stats(
    acc: _StatsAccumulator,
    sensors: SensorTable,
    min_spread_windows: int,
    step_override: FloatArray | None = None,
) -> TrainingStats:
    """Assemble global TrainingStats from accumulated per-block training stats."""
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

    types = sensors.sensor_type
    type_spread = np.array(
        [spreads.get(str(name), 0.0) for name in types], dtype=np.float64
    )
    spread = type_spread.copy()
    own = np.zeros(len(types), dtype=np.bool_)
    for sensor, varied in acc.sensor_varied.items():
        if len(varied) >= min_spread_windows:
            spread[sensor] = float(np.median(varied))
            own[sensor] = True

    if step_override is not None:
        step = step_override.copy()
    else:
        step = acc.exact_step.copy()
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
        row_station = _station_ranks(plan.sensors)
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
            row_station,
            lightweight=False,
            packet_offsets=offsets,
        )
        groups = self.builder.window_groups(
            data, self.builder.min_samples, require_eligible=False
        )
        train = groups.group_window * groups.window_slots < plan.train_split
        late = (
            np.zeros_like(train)
            if plan.late_split is None
            else train & (groups.group_window >= plan.late_split)
        )
        cuts = TimeCuts(train, late)
        if block.block_id in plan.train_dirty:
            dirty = plan.train_dirty[block.block_id]
        elif self.builder.screen is not None:
            dirty = groups.clean & self.builder.screen(data, groups, plan.screen_spread)
        else:
            dirty = np.zeros(len(groups.groups), dtype=np.bool_)
        return PreparedBlock(
            block=block,
            data=data,
            groups=self.builder.without_dirty(groups, dirty),
            cuts=cuts,
            dirty=dirty,
        )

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

    def _pass_metadata(self, source: str, parts: Path) -> _MetadataPassResult:
        """Pass 1a-i: validate bounds, find fast sensors, global start, and rank."""
        injection = self.builder.settings.injection
        if source not in injection.sample_seconds:
            self.builder.check_source(source)  # raises with standard message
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
        blocks = tuple(self.reader.block_bounds(source, parts))

        pattern = injection.skipped_types.get(source)
        presampled = source in self.builder.settings.parquet.presampled
        min_gap = injection.fast_sensor_share * period
        columns = (
            "timestamp",
            "sensor_id",
            "cluster_id",
            "unit",
            "type",
            "lower_range",
            "upper_range",
        )
        seen_meta: dict[str, _SensorMeta] = {}
        first_timestamp: dict[str, float] = {}
        gap_stats: dict[str, SensorGapStats] = {}
        cumulative_packets: dict[str, int] = {}
        packet_offsets: dict[int, dict[str, int]] = {}
        skipped_sensor_ids: set[str] = set()
        skipped_readings = 0
        total_kept = 0

        for block in blocks:
            if pattern is not None:
                skipped_frame = (
                    scan_parts(parts)
                    .filter(
                        (pl.col("timestamp") >= block.t_start)
                        & (pl.col("timestamp") < block.t_end)
                        & pl.col("type").str.contains(pattern)
                    )
                    .group_by("sensor_id")
                    .len()
                    .collect()
                )
                if skipped_frame.height > 0:
                    skipped_sensor_ids.update(skipped_frame["sensor_id"].to_list())
                    skipped_readings += int(skipped_frame["len"].sum())

            frame = self.reader.collect_block(
                parts, source, block, columns, warn_cap=True
            )
            if frame.height == 0:
                continue
            total_kept += frame.height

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
                    seen_meta[sid] = _SensorMeta(
                        cluster_id=clusters[idx],
                        unit=units[idx],
                        sensor_type=types[idx],
                        lower_range=float(lowers[idx]),
                        upper_range=float(uppers[idx]),
                    )

            sensor_codes = (
                frame.drop_in_place("sensor_id")
                .replace_strict(
                    block_sids, list(range(len(block_sids))), return_dtype=pl.Int64
                )
                .to_numpy()
                .astype(np.int64, copy=False)
            )
            times = pop_float_column(frame, "timestamp")
            del frame
            order = np.lexsort((times, sensor_codes))
            bounds = np.flatnonzero(np.diff(sensor_codes[order])) + 1
            block_offsets: dict[str, int] = {}
            for rows in np.split(order, bounds):
                sid = block_sids[int(sensor_codes[rows[0]])]
                sorted_times = times[rows]
                block_first = float(sorted_times[0])
                block_last = float(sorted_times[-1])
                if sid not in first_timestamp or block_first < first_timestamp[sid]:
                    first_timestamp[sid] = block_first
                if presampled:
                    prev_count = cumulative_packets.get(sid, 0)
                    block_offsets[sid] = prev_count
                    cumulative_packets[sid] = prev_count + len(rows)
                gap_stats[sid] = _update_gap_stats(
                    gap_stats.get(sid), sorted_times, block_first, block_last, min_gap
                )
            if presampled:
                packet_offsets[block.block_id] = block_offsets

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
        fast_set = frozenset(fast_ids)

        alive = [sid for sid in seen_meta if sid not in fast_set]
        global_start = min(first_timestamp[sid] for sid in alive)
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
        return _MetadataPassResult(
            source=source,
            period=period,
            every_hours=every_hours,
            window_slots=window_slots,
            global_start=global_start,
            sensors=sensors,
            sensor_rank=sensor_rank,
            fast_sensors=fast_set,
            blocks=blocks,
            packet_offsets=packet_offsets,
        )

    def _pass_cuts(
        self, source: str, parts: Path, meta: _MetadataPassResult
    ) -> _CutsPassResult:
        """Pass 1a-ii: find non-empty blocks and exact global train/validation cuts."""
        _, station = np.unique(meta.sensors.station, return_inverse=True)
        pair_count = int(station.max()) + 1
        n_sensors = len(meta.sensors.sensor_id)
        min_samples = self.builder.min_samples
        columns = ("timestamp", "sensor_id", "label", "event")

        non_empty_blocks: list[BlockBounds] = []
        block_all_windows: list[tuple[BlockBounds, IntArray]] = []
        block_pair_list: list[IntArray] = []
        block_elig_windows: list[IntArray] = []

        for block in meta.blocks:
            frame = self.reader.collect_block(
                parts, source, block, columns, warn_cap=False
            )
            if meta.fast_sensors and frame.height > 0:
                frame = frame.filter(
                    ~pl.col("sensor_id").is_in(list(meta.fast_sensors))
                )
            if frame.height == 0:
                continue
            non_empty_blocks.append(block)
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
            window = slot // meta.window_slots

            group_window, group_sensor, eligible = _group_eligibility(
                window, sensor, label, event, n_sensors, min_samples
            )
            block_all_windows.append((block, np.unique(group_window)))
            if eligible.any():
                elig_win = group_window[eligible]
                elig_sen = group_sensor[eligible]
                block_pair_list.append(
                    np.unique(elig_win * pair_count + station[elig_sen])
                )
                block_elig_windows.append(elig_win)

        if not block_pair_list:
            raise NoEligibleWindows(
                f"{source}: no clean sensor-window with {min_samples}+ readings"
            )
        injection = self.builder.settings.injection
        all_pairs = np.unique(np.concatenate(block_pair_list))
        train_split = float(
            np.quantile(
                all_pairs // pair_count * meta.window_slots, injection.train_share
            )
        )
        all_elig_windows = np.concatenate(block_elig_windows)
        train_windows = all_elig_windows[
            all_elig_windows * meta.window_slots < train_split
        ]
        late_split = (
            float(np.quantile(train_windows, 1 - injection.validation_share))
            if len(train_windows)
            else None
        )
        train_blocks = tuple(
            block
            for block, wins in block_all_windows
            if bool((wins * meta.window_slots < train_split).any())
        )
        return _CutsPassResult(
            non_empty_blocks=tuple(non_empty_blocks),
            train_blocks=train_blocks,
            train_split=train_split,
            late_split=late_split,
        )

    def _pass_training_stats(
        self,
        meta: _MetadataPassResult,
        cuts: _CutsPassResult,
        parts: Path,
    ) -> tuple[TrainingStats, FloatArray, dict[int, BoolArray]]:
        """Pass 1b: compute pre-screen spreads, run QARTOD once, and finalize stats."""
        columns = ("timestamp", "sensor_id", "value", "label", "event")
        n_sensors = len(meta.sensors.sensor_id)
        min_samples = self.builder.min_samples
        min_spread_windows = self.builder.settings.injection.min_spread_windows
        block_hours = self.builder.settings.injection.block_hours
        row_station = _station_ranks(meta.sensors)

        acc1 = _new_stats_accumulator(n_sensors)
        for block in cuts.train_blocks:
            frame = self.reader.collect_block(
                parts, meta.source, block, columns, warn_cap=False
            )
            block_data = _block_source_readings(meta, block_hours, row_station, frame)
            groups = self.builder.window_groups(
                block_data, min_samples, require_eligible=False
            )
            train = groups.group_window * groups.window_slots < cuts.train_split
            _accumulate_stats(
                acc1, block_data, groups, groups.clean & train, min_samples
            )

        step1, straddling1 = _resolve_bucket_steps(acc1)
        if straddling1:
            step1 = self._recompute_straddling_steps(
                meta,
                cuts,
                parts,
                row_station,
                straddling1,
                acc1.abs_max,
                step1,
                train_dirty=None,
            )
        initial_stats = _finalize_stats(
            acc1, meta.sensors, min_spread_windows, step_override=step1
        )
        if self.builder.screen is None:
            return initial_stats, initial_stats.screen_spread, {}

        acc2 = _new_stats_accumulator(n_sensors)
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
            dirty = groups.clean & self.builder.screen(
                block_data, groups, initial_stats.screen_spread
            )
            train_dirty[block.block_id] = dirty
            _accumulate_stats(
                acc2,
                block_data,
                groups,
                groups.clean & ~dirty & train,
                min_samples,
                global_abs_max=None,
            )

        step2, straddling2 = _resolve_bucket_steps(acc2)
        if straddling2:
            step2 = self._recompute_straddling_steps(
                meta,
                cuts,
                parts,
                row_station,
                straddling2,
                acc2.abs_max,
                step2,
                train_dirty=train_dirty,
            )
        final_stats = _finalize_stats(
            acc2, meta.sensors, min_spread_windows, step_override=step2
        )
        return final_stats, initial_stats.screen_spread, train_dirty

    def _recompute_straddling_steps(
        self,
        meta: _MetadataPassResult,
        cuts: _CutsPassResult,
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
        target_set = set(straddling)
        acc = _new_stats_accumulator(len(meta.sensors.sensor_id))
        for block in cuts.train_blocks:
            frame = self.reader.collect_block(
                parts, meta.source, block, columns, warn_cap=False
            )
            block_data = _block_source_readings(meta, block_hours, row_station, frame)
            groups = self.builder.window_groups(
                block_data, min_samples, require_eligible=False
            )
            train = groups.group_window * groups.window_slots < cuts.train_split
            mask = groups.clean & train
            if train_dirty is not None:
                mask = mask & ~train_dirty[block.block_id]
            mask = mask & np.isin(groups.group_sensor, list(target_set))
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
