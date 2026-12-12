"""Labelled sensor-windows with injected faults, from any loader's readings.

``read`` turns a loader's stream into numpy columns once (slow); ``build`` cuts them
into sensor-windows, injects faults with one seed and builds the features (fast).
The targets come in the research notebook's order, and a seed always gives the same
dataset. A window with a fault of its own (``screen``) or an injected one that does not
show has no row (#186).
"""

import dataclasses
import math
import re
from array import array
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta

import numpy as np

from guardian_layer.ai.datasets.common import in_sampled_block
from guardian_layer.ai.datasets.injection import FaultInjector, varied_spreads
from guardian_layer.models.dataset import Process, Screen
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.dataset_config import DatasetSettings, get_dataset_settings
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import (
    Anomalies,
    BoolArray,
    ChunkRows,
    FaultTargets,
    FloatArray,
    IntArray,
    LabeledReading,
    Metadata,
    RawReadings,
    ReadInfo,
    ReadingColumns,
    Sensor,
    SensorSeries,
    SensorTable,
    SourceReadings,
    StrArray,
    TimeCuts,
    TrainingStats,
    WindowChunk,
    WindowDataset,
    WindowGroups,
)

logger = get_logger(__name__)


def natural_key(text: str) -> tuple[str | int, ...]:
    """Sort key comparing digit runs as numbers: "2" before "10" (Intel Lab motes)."""
    # a split on a captured group alternates text and digit runs: odd parts are digits
    return tuple(
        int(part) if index % 2 else part
        for index, part in enumerate(re.split(r"(\d+)", text))
    )


def smallest_step(values: FloatArray) -> float:
    """The smallest gap between two different values, 0 when there is only one."""
    distinct = np.unique(values)
    gaps = np.diff(distinct)
    # far below any sensor's resolution: one value written as two floats
    gaps = gaps[gaps > 1e-9 * np.abs(distinct[[0, -1]]).max()]
    return float(gaps.min()) if len(gaps) else 0.0


# the former PreProcess.process, kept here until the orchestrator chains the
# stages; drop this and call the orchestrator once it exists
def window_series(
    preprocessor: PreProcess, window: list[Sensor]
) -> dict[str, SensorSeries]:
    """Each sensor_id in the window to its finite, deduplicated series, cleaned too."""
    unique, counters = preprocessor.deduplicate(preprocessor.finite(window))
    by_sensor: dict[str, list[Sensor]] = {}
    by_cluster: dict[str, list[Sensor]] = {}
    for reading in unique:
        by_sensor.setdefault(reading.sensor_id, []).append(reading)
        by_cluster.setdefault(preprocessor.cluster_key(reading), []).append(reading)
    series: dict[str, SensorSeries] = {}
    for sensor_id, readings in by_sensor.items():
        cluster = preprocessor.cluster_key(readings[0])
        times, raw = preprocessor.sensor_series(readings)
        series[sensor_id] = SensorSeries(
            readings=readings,
            cluster=cluster,
            peers=by_cluster[cluster],
            times=times,
            raw=raw,
            cleaned=preprocessor.clean(raw),
            counters=counters[sensor_id],
        )
    return series


def process_window(
    preprocessor: PreProcess,
    decompose: Decompose,
    method: str,
    window: list[Sensor],
    series: dict[str, SensorSeries] | None = None,
) -> dict[str, dict[str, float]]:
    """Map each sensor_id in the window to its features (keys: feature_keys, then
    short_keys for the short-window model). ``series``: the window's window_series,
    when the caller built it already."""
    if series is None:
        series = window_series(preprocessor, window)
    features: dict[str, dict[str, float]] = {}
    short: dict[str, dict[str, float]] = {}
    summaries = []
    for sensor_id, sensor in series.items():
        readings, cluster, times = sensor.readings, sensor.cluster, sensor.times
        value_range = preprocessor.find_range(readings, sensor.peers)
        values = preprocessor.normalize(sensor.raw, value_range)
        features[sensor_id] = {
            **preprocessor.value_features(times, values, value_range is not None),
            **sensor.counters,
            **decompose.caller(method, preprocessor.resample(times, values)),
        }
        short[sensor_id] = preprocessor.cleaned_short_features(
            decompose, times, sensor.cleaned
        )
        summaries.append(
            preprocessor.sensor_summary(sensor_id, readings, values, cluster)
        )
    for sensor_id, spatial in preprocessor.spatial_features(summaries).items():
        features[sensor_id].update(spatial)
    for sensor_id, row in short.items():  # last: feature_keys stay a prefix
        features[sensor_id].update(row)
    return features


def table_sensors(
    table: SensorTable,
    base: datetime,
    slot_seconds: float,
    rows: Iterable[tuple[int, float, int, float, float, int]],
    *,
    trusted: bool,
) -> list[Sensor]:
    """Sensors from (slot, value, packet_order, lat, lon, sensor index) rows, slot n
    at base + n * slot_seconds. ``trusted``: the rows come from the validated read
    cache, so SensorValidator does not run on them: no per-reading field, metadata,
    unit or timestamp check, and no OUT_OF_RANGE quality flag. The caller checks the
    values it changed (chunk_rows: finite values, no rebuilt timestamp in the
    future)."""
    sensors: list[Sensor] = []
    for slot, value, order, lat, lon, index in rows:
        fields = {
            "sensor_id": str(table.sensor_id[index]),
            "cluster_id": str(table.cluster_id[index]),
            "value": value,
            "unit": str(table.unit[index]),
            "timestamp": base + timedelta(seconds=slot * slot_seconds),
            "metadata": Metadata(
                lat=optional(lat),
                lon=optional(lon),
                packet_order=order,
                type=str(table.sensor_type[index]),
                lower_range=optional(float(table.lower_range[index])),
                upper_range=optional(float(table.upper_range[index])),
            ),
        }
        sensors.append(
            Sensor.model_validate(fields, context={"trusted": True})
            if trusted
            else Sensor(**fields)
        )
    return sensors


def chunk_sensors(chunk: WindowChunk, rows: slice) -> list[Sensor]:
    """The chunk's readings in ``rows`` as Sensors (faulted values)."""
    return table_sensors(
        chunk.sensors,
        chunk.base,
        chunk.slot_seconds,
        zip(
            chunk.slot[rows].tolist(),
            chunk.values[rows].tolist(),
            chunk.packet_order[rows].tolist(),
            chunk.lat[rows].tolist(),
            chunk.lon[rows].tolist(),
            chunk.sensor[rows].tolist(),
            strict=True,
        ),
        trusted=chunk.trusted,
    )


def trusted_error(chunk: WindowChunk) -> str | None:
    """What SensorValidator would reject in a trusted chunk, else None: its faulted
    values must be finite, and its rebuilt timestamps (base + slot * slot_seconds,
    synthetic when the windows are in slots) not in the future."""
    if not np.isfinite(chunk.values).all():
        return "value must be finite"
    # the same sum table_sensors makes per reading, for the latest slot only
    latest = chunk.base + timedelta(seconds=int(chunk.slot.max()) * chunk.slot_seconds)
    if latest > datetime.now(UTC):
        return "timestamp must not be in the future"
    return None


def chunk_rows(chunk: WindowChunk) -> ChunkRows:
    """The feature rows of the chunk's windows, and the sensor-window of each row.

    Module-level, so a process pool can pickle it. A trusted chunk skips the
    per-reading validator, so trusted_error checks it here, once for the chunk.
    """
    error = trusted_error(chunk) if chunk.trusted else None
    if error is not None:
        raise ValueError(error)
    sensor_ids = chunk.sensors.sensor_id.tolist()
    rows: list[list[float]] = []
    kept: list[int] = []
    # the readings are sorted by slot: each window's rows are one run
    starts = np.concatenate(([0], np.flatnonzero(np.diff(chunk.window)) + 1))
    stops = np.append(starts[1:], len(chunk.window))
    for start, stop in zip(starts.tolist(), stops.tolist(), strict=True):
        by_id = {
            sensor_ids[index]: group
            for index, group in zip(
                chunk.sensor[start:stop].tolist(),
                chunk.group[start:stop].tolist(),
                strict=True,
            )
        }
        sensors = chunk_sensors(chunk, slice(start, stop))
        for sensor_id, features in chunk.process(
            chunk.preprocessor, chunk.decompose, chunk.method, sensors
        ).items():
            kept.append(by_id[sensor_id])
            rows.append([features[key] for key in chunk.feature_keys])
    return ChunkRows(rows=rows, kept=np.array(kept, dtype=np.int64))


def run_sequential(chunks: list[WindowChunk]) -> list[ChunkRows]:
    """Each chunk in turn, in this process: the default chunk runner."""
    return [chunk_rows(chunk) for chunk in chunks]


# runs chunk_rows on each chunk, results in the chunks' order (a pool may inject one)
ChunkRunner = Callable[[list[WindowChunk]], list[ChunkRows]]


def optional(number: float) -> float | None:
    """NaN (how the columns store "none") back to None."""
    return None if math.isnan(number) else number


def station_of(sensor_id: str, sensor_type: str) -> str:
    """The station inside a "source:station:type" sensor id."""
    return sensor_id.partition(":")[2].removesuffix(":" + sensor_type)


class NoEligibleWindows(ValueError):
    """Raised when a source has no clean sensor-window with enough readings."""


class LabelledWindows:
    def __init__(
        self,
        settings: DatasetSettings | None = None,
        method: str | None = None,
        injector: FaultInjector | None = None,
        preprocessor: PreProcess | None = None,
        decompose: Decompose | None = None,
        min_samples: int | None = None,
        screen: Screen | None = None,
    ):
        self.settings = settings or get_dataset_settings()
        self.preprocessor = preprocessor or PreProcess(method)
        self.method = self.preprocessor.method
        self.decompose = decompose or Decompose()
        self.injector = injector or FaultInjector(self.settings.injection)
        self.screen = screen
        self.min_samples = (
            self.decompose.settings.min_samples if min_samples is None else min_samples
        )

    def read(self, source: str, readings: Iterable[LabeledReading]) -> SourceReadings:
        """The source's readings as columns, on its sample-period time grid."""
        period, every_hours = self.check_source(source)
        raw = self.collect(source, readings, every_hours)
        return self.finish(source, raw, period, every_hours)

    def finish(
        self, source: str, raw: RawReadings, period: float, every_hours: int
    ) -> SourceReadings:
        """The collected readings (or a Parquet copy's, #158) on the time grid."""
        keep = self.drop_skipped(source, raw)
        keep = self.drop_fast(source, raw, period, keep)
        ranked = self.rank_sensors(raw, keep)
        data = self.assemble(source, raw, keep, ranked, period, every_hours)
        logger.info(
            "Read source",
            source=source,
            readings=len(data.readings.slot),
            sensors=len(data.sensors.sensor_id),
            sample_seconds=period,
            every_hours=every_hours,
        )
        return data

    def check_source(self, source: str) -> tuple[float, int]:
        """The source's (period, every n hours); warns on short blocks."""
        s = self.settings.injection
        if source not in s.sample_seconds:
            raise ValueError(
                f"no sample period for source {source!r}: measure it and add it to "
                "datasets.injection.sample_seconds"
            )
        period = s.sample_seconds[source]
        every_hours = s.sample_every_hours.get(source, 1)
        window_seconds = self.slots_per_window(period) * period
        if every_hours > 1 and s.block_hours * 3600 < window_seconds:
            logger.warning(
                "Sampled blocks are shorter than a window: the block edges cut "
                "every window",
                source=source,
                block_hours=s.block_hours,
                window_seconds=window_seconds,
            )
        return period, every_hours

    def slots_per_window(self, period: float) -> int:
        """Time slots per window: window_slots, or window_seconds cut into periods."""
        s = self.settings.injection
        if s.window_seconds is None:
            return s.window_slots
        # at least one: a window shorter than one period still holds a reading
        return max(1, round(s.window_seconds / period))

    def slot_seconds(self, data: SourceReadings) -> float:
        """Windows set in seconds keep the readings' real spacing, as live; else one
        second per slot, as the notebook did (#95)."""
        if self.settings.injection.window_seconds is None:
            return 1.0
        return float(data.info.sample_seconds)

    def collect(
        self, source: str, readings: Iterable[LabeledReading], every_hours: int
    ) -> RawReadings:
        """The sampled readings as columns, in loader order."""
        s = self.settings.injection
        pattern = s.skipped_types.get(source)
        compiled = None if pattern is None else re.compile(pattern)
        label_index = {label.value: index for index, label in enumerate(Anomalies)}

        # array.array: 8 bytes a value, where a list of Python floats costs ~32
        time, value, lat, lon = array("d"), array("d"), array("d"), array("d")
        sensor, packet_order = array("q"), array("q")
        label, event = array("b"), array("b")
        ids: dict[str, int] = {}  # sensor_id -> index, first-seen
        # one value per sensor, first-seen, filled in the same loop as ids
        clusters: list[str] = []
        units: list[str] = []
        types: list[str] = []
        lowers: list[float] = []
        uppers: list[float] = []
        kept = 0
        skipped_ids: set[str] = set()
        skipped_readings = 0
        for reading in readings:
            moment = reading.sensor.timestamp.timestamp()
            # the rule the biggest loaders already apply to raw lines
            if not in_sampled_block(moment, every_hours, s.block_hours):
                continue
            meta = reading.sensor.metadata
            if meta is None:  # every loader sets it: packet_order and type live there
                raise ValueError(
                    f"{source}: reading without metadata: {reading.sensor.sensor_id}"
                )
            if compiled is not None and compiled.search(meta.type):
                skipped_ids.add(reading.sensor.sensor_id)
                skipped_readings += 1
                continue
            if kept == s.max_readings:  # the safety net, counted after sampling
                logger.warning(
                    "Stopped reading at max_readings",
                    source=source,
                    max_readings=s.max_readings,
                )
                break
            kept += 1
            index = ids.setdefault(reading.sensor.sensor_id, len(ids))
            if index == len(clusters):
                clusters.append(reading.sensor.cluster_id)
                units.append(reading.sensor.unit)
                types.append(meta.type)
                lowers.append(
                    math.nan if meta.lower_range is None else meta.lower_range
                )
                uppers.append(
                    math.nan if meta.upper_range is None else meta.upper_range
                )
            time.append(moment)
            value.append(reading.sensor.value)
            lat.append(math.nan if meta.lat is None else meta.lat)
            lon.append(math.nan if meta.lon is None else meta.lon)
            sensor.append(index)
            packet_order.append(meta.packet_order)
            label.append(-1 if reading.label is None else label_index[reading.label])
            event.append(reading.event)
        if not time:
            if skipped_readings:
                raise ValueError(
                    f"{source}: no reading left after skipping the types {pattern}"
                )
            raise ValueError(
                f"{source}: no reading (empty source, or none in the sampled hours)"
            )
        if skipped_readings:
            # sensors as an int, not a list: data.py reads lists as fast sensors
            logger.info(
                "Skipped sensor types",
                source=source,
                sensors=len(skipped_ids),
                readings=skipped_readings,
            )
        return RawReadings(
            time=np.asarray(time),
            value=np.asarray(value),
            lat=np.asarray(lat),
            lon=np.asarray(lon),
            sensor=np.asarray(sensor),
            packet_order=np.asarray(packet_order),
            label=np.asarray(label),
            event=np.asarray(event).astype(np.bool_),
            sensor_id=np.array(list(ids), dtype=np.str_),
            cluster_id=np.array(clusters, dtype=np.str_),
            unit=np.array(units, dtype=np.str_),
            sensor_type=np.array(types, dtype=np.str_),
            lower_range=np.array(lowers, dtype=np.float64),
            upper_range=np.array(uppers, dtype=np.float64),
        )

    def drop_skipped(self, source: str, raw: RawReadings) -> BoolArray:
        """Which readings to keep: those whose sensor type is not skipped."""
        pattern = self.settings.injection.skipped_types.get(source)
        if pattern is None:
            return np.ones(len(raw.sensor), dtype=np.bool_)
        compiled = re.compile(pattern)
        skipped_sensors = np.array(
            [bool(compiled.search(str(kind))) for kind in raw.sensor_type],
            dtype=np.bool_,
        )
        if not skipped_sensors.any():
            return np.ones(len(raw.sensor), dtype=np.bool_)
        keep = ~skipped_sensors[raw.sensor]
        if not keep.any():  # raised, not logged: one event is never both
            raise ValueError(
                f"{source}: no reading left after skipping the types {pattern}"
            )
        dropped_sensors = int(skipped_sensors.sum())
        if dropped_sensors:
            # sensors as an int, not a list: data.py reads lists as fast sensors
            logger.info(
                "Skipped sensor types",
                source=source,
                sensors=dropped_sensors,
                readings=int((~keep).sum()),
            )
        return keep

    def drop_fast(
        self, source: str, raw: RawReadings, period: float, keep: BoolArray
    ) -> BoolArray:
        """Which readings to keep: those of the sensors not faster than the period."""
        all_kept = bool(keep.all())
        fast = self.fast_sensors(
            raw.time if all_kept else raw.time[keep],
            raw.sensor if all_kept else raw.sensor[keep],
            self.settings.injection.fast_sensor_share * period,
        )
        names = [str(raw.sensor_id[index]) for index in fast]
        if fast:
            keep = keep & ~np.isin(raw.sensor, fast)
        if not keep.any():  # raised, not logged: one event is never both
            raise ValueError(
                f"{source}: no reading left after dropping fast sensors: {names}"
            )
        if fast:
            logger.warning(
                "Dropped sensors faster than their source's sample period",
                source=source,
                sensors=names,
            )
        return keep

    def rank_sensors(self, raw: RawReadings, keep: BoolArray) -> IntArray:
        """The kept sensors' first-seen indices, in the notebook's (mote, type) target
        order: station in natural order, then type first-seen."""
        alive = np.unique(raw.sensor if keep.all() else raw.sensor[keep]).tolist()
        sensor_ids, types = raw.sensor_id.tolist(), raw.sensor_type.tolist()
        type_rank = {
            kind: rank
            for rank, kind in enumerate(dict.fromkeys(types[index] for index in alive))
        }
        # the index last keeps equal (station, type) sensors in first-seen order
        order = sorted(
            (
                natural_key(station_of(sensor_ids[index], types[index])),
                type_rank[types[index]],
                index,
            )
            for index in alive
        )
        return np.array([index for *_, index in order], dtype=np.int64)

    def assemble(
        self,
        source: str,
        raw: RawReadings,
        keep: BoolArray,
        ranked: IntArray,
        period: float,
        every_hours: int,
    ) -> SourceReadings:
        """The kept readings on the slot grid, sorted, with the sensors renumbered by
        rank so the sensor index is the target rank."""
        sensor_ids, types = raw.sensor_id.tolist(), raw.sensor_type.tolist()
        stations = [
            station_of(sensor_ids[index], types[index]) for index in ranked.tolist()
        ]
        rank = np.full(len(sensor_ids), -1, dtype=np.int64)
        rank[ranked] = np.arange(len(ranked))

        # stations numbered in the same natural order, for the row sort below
        station_rank = {name: n for n, name in enumerate(dict.fromkeys(stations))}
        row_station = np.array([station_rank[name] for name in stations])

        all_kept = bool(keep.all())
        times = raw.time if all_kept else raw.time[keep]
        sensors = rank[raw.sensor if all_kept else raw.sensor[keep]]
        start = float(times.min())
        slot = np.round((times - start) / period).astype(np.int64)
        # rows by (slot, station, time, loader order): the notebook's (slot, mote)
        # order, so a station reporting twice in one slot gives all the types of its
        # first row, then of its second, as to_messages did. The target and group
        # order come from the sensor index in build, not from this sort.
        rows = np.lexsort((np.arange(len(times)), times, row_station[sensors], slot))
        chosen = rows if all_kept else np.flatnonzero(keep)[rows]

        return SourceReadings(
            readings=ReadingColumns(
                slot=slot[rows],
                value=raw.value[chosen],
                packet_order=raw.packet_order[chosen],
                lat=raw.lat[chosen],
                lon=raw.lon[chosen],
                label=raw.label[chosen],
                event=raw.event[chosen],
                sensor=sensors[rows],
            ),
            sensors=SensorTable(
                sensor_id=raw.sensor_id[ranked],
                cluster_id=raw.cluster_id[ranked],
                unit=raw.unit[ranked],
                sensor_type=raw.sensor_type[ranked],
                station=np.array(stations, dtype=np.str_),
                lower_range=raw.lower_range[ranked],
                upper_range=raw.upper_range[ranked],
            ),
            info=ReadInfo(
                source=np.array(source, dtype=np.str_),
                start=np.array(start, dtype=np.float64),
                sample_seconds=np.array(period, dtype=np.float64),
                every_hours=np.array(every_hours, dtype=np.int64),
                block_hours=np.array(self.settings.injection.block_hours, np.int64),
                label_names=np.array(
                    [label.value for label in Anomalies], dtype=np.str_
                ),
            ),
        )

    def fast_sensors(
        self, times: FloatArray, sensors: IntArray, min_gap: float
    ) -> list[int]:
        """Sensors whose median gap between readings is under ``min_gap``: at one slot
        per period, several of their readings would share a time."""
        order = np.lexsort((times, sensors))
        bounds = np.flatnonzero(np.diff(sensors[order])) + 1
        return [
            int(sensors[rows[0]])
            for rows in np.split(order, bounds)
            if len(rows) > 1 and np.median(np.diff(times[rows])) < min_gap
        ]

    def build(
        self,
        data: SourceReadings,
        seed: int,
        kinds: tuple[str, ...] | None = None,
        process: Process = process_window,
        feature_keys: tuple[str, ...] | None = None,
        chunks: int = 1,
        run: ChunkRunner = run_sequential,
        trusted: bool = False,
    ) -> WindowDataset:
        """One feature row per sensor-window, after injecting faults with this seed.

        The windows are cut into ``chunks`` runs of whole windows that ``run`` turns
        into rows; the rows are the same for any chunk count. ``trusted``: ``data``
        comes from the validated read cache, so the readings skip the per-reading
        validator (the faulted values are still checked finite).
        """
        s = self.settings.injection
        if kinds is None:
            kinds = (*s.fault_kinds, *s.fabricated_kinds)
        if feature_keys is None:
            feature_keys = self.preprocessor.feature_keys()

        groups, cuts, stats, dirty = self.screened(data)
        values, kind, out_of_range, hidden = self.inject_groups(
            data, groups, cuts, stats, seed, kinds
        )
        rows, out = self.window_features(
            data, groups, values, process, feature_keys, chunks, run, trusted
        )
        dataset = self.assemble_dataset(
            data,
            groups,
            cuts,
            stats,
            dirty,
            hidden,
            kind,
            out_of_range,
            rows,
            out,
            kinds,
            feature_keys,
        )
        logger.info(
            "Built windows",
            source=str(data.info.source),
            seed=seed,
            windows=len(dataset.label),
            injected=int(dataset.label.sum()),
            real_faults=int(dataset.real_fault.sum()),
            events=int(dataset.event.sum()),
            screened=int(dirty.sum()),
            hidden_faults=int(hidden.sum()),
        )
        return dataset

    def assemble_dataset(
        self,
        data: SourceReadings,
        groups: WindowGroups,
        cuts: TimeCuts,
        stats: TrainingStats,
        dirty: BoolArray,
        hidden: BoolArray,
        kind: list[str],
        out_of_range: BoolArray,
        rows: list[list[float]],
        out: IntArray,
        kinds: tuple[str, ...],
        feature_keys: tuple[str, ...],
    ) -> WindowDataset:
        """Assemble the final WindowDataset after feature extraction."""
        # dropped last: the neighbours' features read these windows, as they do live
        kept = ~(dirty | hidden)[out]
        out = out[kept]
        features = np.array(rows, dtype=np.float64).reshape(-1, len(feature_keys))

        kind_column = np.array([kind[g] for g in out], dtype=np.str_)
        return WindowDataset(
            features=features[kept],
            label=np.isin(kind_column, kinds),
            kind=kind_column,
            sensor_type=groups.group_type[out],
            real_fault=groups.real[out],
            event=groups.event[out],
            source_label=np.array(
                [self.source_label(data, groups.groups[g]) for g in out],
                dtype=np.str_,
            ),
            train=cuts.train[out],
            late=cuts.late[out],
            out_of_range=out_of_range[out],
            sensor_id=data.sensors.sensor_id[groups.group_sensor[out]],
            window=groups.group_window[out],
            dataset=np.full(len(out), str(data.info.source)),
            spreads=stats.spreads,
        )

    def window_groups(
        self, data: SourceReadings, min_samples: int, require_eligible: bool = True
    ) -> WindowGroups:
        """The sensor-windows: the rows of each (window, sensor), in time order, and
        which are real faults, events, clean, or clean with min_samples+ readings."""
        # the sensor index is its target rank, so groups come in target order
        window_slots = self.slots_per_window(float(data.info.sample_seconds))
        window = data.readings.slot // window_slots
        keys = window * len(data.sensors.sensor_id) + data.readings.sensor
        order = np.argsort(keys, kind="stable")
        starts = np.concatenate(([0], np.flatnonzero(np.diff(keys[order])) + 1))
        group_window = window[order[starts]]
        group_sensor = data.readings.sensor[order[starts]]
        real = np.logical_or.reduceat(data.readings.label[order] >= 0, starts)
        event = (
            np.logical_or.reduceat(data.readings.event[order], starts) & ~real
        )  # real beats event
        clean = ~real & ~event
        sizes = np.diff(np.concatenate((starts, [len(order)])))
        eligible = clean & (sizes >= min_samples)
        if (
            require_eligible and not eligible.any()
        ):  # np.quantile of nothing fails unclearly
            raise NoEligibleWindows(
                f"{data.info.source}: no clean sensor-window with "
                f"{min_samples}+ readings"
            )
        return WindowGroups(
            window_slots=window_slots,
            window=window,
            groups=np.split(order, starts[1:]),
            group_window=group_window,
            group_sensor=group_sensor,
            group_type=data.sensors.sensor_type[group_sensor],
            real=real,
            event=event,
            clean=clean,
            eligible=eligible,
        )

    def time_cuts(self, data: SourceReadings, groups: WindowGroups) -> TimeCuts:
        """The train/test cut, and the cut inside the training windows after which
        they validate."""
        train = self.split_by_time(data, groups)
        windows = groups.group_window[groups.eligible & train]
        late = np.zeros_like(train)
        if len(windows):
            share = self.settings.injection.validation_share
            late = train & (groups.group_window >= np.quantile(windows, 1 - share))
        return TimeCuts(train, late)

    def split_by_time(self, data: SourceReadings, groups: WindowGroups) -> BoolArray:
        """Which sensor-windows train: those before a quantile of the start slots of
        the eligible (window, station) pairs, each counted once, as the notebook
        counts a mote."""
        train_share = self.settings.injection.train_share
        _, station = np.unique(data.sensors.station, return_inverse=True)
        pair_count = int(station.max()) + 1
        pairs = np.unique(
            groups.group_window[groups.eligible] * pair_count
            + station[groups.group_sensor[groups.eligible]]
        )
        split = float(
            np.quantile(pairs // pair_count * groups.window_slots, train_share)
        )
        return groups.group_window * groups.window_slots < split

    def screened(
        self, data: SourceReadings
    ) -> tuple[WindowGroups, TimeCuts, TrainingStats, BoolArray]:
        """The sensor-windows once the ``screen`` has run, their time cuts and normal
        values, and which of them it took out of the clean ones."""
        groups = self.window_groups(data, self.min_samples)
        # before the screening, which then cannot move them
        cuts = self.time_cuts(data, groups)
        stats = self.training_stats(data, groups, cuts.train, self.min_samples)
        dirty = np.zeros(len(groups.groups), dtype=np.bool_)
        if self.screen is not None:
            dirty = groups.clean & self.screen(data, groups, stats.screen_spread)
            groups = self.without_dirty(groups, dirty)
            stats = self.training_stats(data, groups, cuts.train, self.min_samples)
        return groups, cuts, stats, dirty

    def without_dirty(self, groups: WindowGroups, dirty: BoolArray) -> WindowGroups:
        """The same sensor-windows, the ``dirty`` ones no longer clean."""
        return dataclasses.replace(
            groups, clean=groups.clean & ~dirty, eligible=groups.eligible & ~dirty
        )

    def training_stats(
        self,
        data: SourceReadings,
        groups: WindowGroups,
        train: BoolArray,
        min_samples: int,
    ) -> TrainingStats:
        """The spread, range and step of the values, from the clean training
        sensor-windows only."""
        by_type: dict[str, list[FloatArray]] = {}
        by_sensor: dict[int, list[FloatArray]] = {}
        for g in np.flatnonzero(groups.clean & train):
            readings = data.readings.value[groups.groups[g]]
            by_type.setdefault(str(groups.group_type[g]), []).append(readings)
            by_sensor.setdefault(int(groups.group_sensor[g]), []).append(readings)
        spreads = self.injector.within_window_spreads(by_type, min_samples)
        logger.debug("Training statistics", spreads=spreads)
        ranges = {
            name: self.value_range(data, name, arrays)
            for name, arrays in by_type.items()
        }
        types = data.sensors.sensor_type
        type_spread = np.array([spreads.get(str(name), 0.0) for name in types])
        spread, own = self.sensor_spreads(type_spread, by_sensor, min_samples)
        step = self.sensor_steps(types, by_sensor)
        sized = np.maximum(spread, step)
        screened = np.where(spread > 0, sized, 0.0)
        return TrainingStats(spreads, ranges, sized, step, own, screened)

    def sensor_spreads(
        self,
        type_spread: FloatArray,
        by_sensor: dict[int, list[FloatArray]],
        min_samples: int,
    ) -> tuple[FloatArray, BoolArray]:
        """Each sensor's spread, its type's when too few of its windows vary, and
        whether it is its own."""
        spread = type_spread.copy()
        own = np.zeros(len(spread), dtype=np.bool_)
        for sensor, arrays in by_sensor.items():
            varied = varied_spreads(arrays, min_samples)
            if len(varied) >= self.settings.injection.min_spread_windows:
                spread[sensor] = np.median(varied)
                own[sensor] = True
        return spread, own

    def sensor_steps(
        self, types: StrArray, by_sensor: dict[int, list[FloatArray]]
    ) -> FloatArray:
        """Each sensor's smallest change of value, or its type's smallest when it has
        no clean training window, or flat ones only."""
        step = np.zeros(len(types))
        for sensor, arrays in by_sensor.items():
            step[sensor] = smallest_step(np.concatenate(arrays))
        for name in np.unique(types):
            known = step[(types == name) & (step > 0)]
            if len(known):
                step[(types == name) & (step == 0)] = known.min()
        return step

    def fault_targets(
        self,
        data: SourceReadings,
        groups: WindowGroups,
        cuts: TimeCuts,
        stats: TrainingStats,
        index: IntArray,
    ) -> FaultTargets:
        """The sensor-windows ``index`` as fault targets."""
        sensor, window = groups.group_sensor[index], groups.group_window[index]
        # a fault goes on into its sensor's next window, unless that is not a target
        # or lies past the test or the validation cut
        order = np.lexsort((window, sensor))
        before, after = order[:-1], order[1:]
        linked = (
            (sensor[before] == sensor[after])
            & (window[before] + 1 == window[after])
            & (cuts.train[index[before]] == cuts.train[index[after]])
            & (cuts.late[index[before]] == cuts.late[index[after]])
        )
        following = np.full(len(index), -1, dtype=np.int64)
        following[before[linked]] = after[linked]
        seconds = self.slot_seconds(data)
        return FaultTargets(
            source=str(data.info.source),
            rows=[groups.groups[group] for group in index],
            following=following,
            train=cuts.train[index],
            spread=stats.sensor_spread[sensor],
            step=stats.sensor_step[sensor],
            ranges=[stats.ranges[str(name)] for name in groups.group_type[index]],
            seconds=data.readings.slot * seconds,
            window_seconds=groups.window_slots * seconds,
            slot_seconds=seconds,
        )

    def inject_groups(
        self,
        data: SourceReadings,
        groups: WindowGroups,
        cuts: TimeCuts,
        stats: TrainingStats,
        seed: int | Sequence[int],
        kinds: tuple[str, ...],
    ) -> tuple[FloatArray, list[str], BoolArray, BoolArray]:
        """The faulty values, the kind of each sensor-window ("", an injected kind,
        "real_fault" or "event"), whether it went out of its range, and whether it
        holds a fault that does not show. The only step that draws random numbers."""
        # a type with no clean training window has no spread or range;
        # dropped before any random draw so the draws of the others stay the same
        types = groups.group_type
        missing = sorted(set(types[groups.eligible].tolist()) - stats.ranges.keys())
        if missing:
            logger.warning(
                "Not injecting types with no clean training window",
                source=str(data.info.source),
                types=missing,
            )
        index = np.flatnonzero(groups.eligible & ~np.isin(types, missing))
        logger.info(
            "Sized faults",
            source=str(data.info.source),
            sensors=len(stats.own_spread),
            # the sensors whose faults take their type's spread, not their own
            type_spread=int((~stats.own_spread).sum()),
        )
        faults = self.injector.inject(
            data.readings.value,
            self.fault_targets(data, groups, cuts, stats, index),
            np.random.default_rng(seed),
            kinds,
        )
        kind = [
            "real_fault" if r else "event" if e else ""
            for r, e in zip(groups.real, groups.event, strict=True)
        ]
        out_of_range = np.zeros(len(groups.groups), dtype=np.bool_)
        for g, applied_kind in zip(index, faults.kinds, strict=True):
            if applied_kind:
                kind[g] = applied_kind
                low, high = stats.ranges[str(types[g])]
                faulted = faults.values[groups.groups[g]]
                out_of_range[g] = bool(((faulted < low) | (faulted > high)).any())
        hidden = np.zeros(len(groups.groups), dtype=np.bool_)
        hidden[index] = faults.excluded
        return faults.values, kind, out_of_range, hidden

    def window_features(
        self,
        data: SourceReadings,
        groups: WindowGroups,
        values: FloatArray,
        process: Process,
        feature_keys: tuple[str, ...],
        chunks: int = 1,
        run: ChunkRunner = run_sequential,
        trusted: bool = False,
    ) -> tuple[list[list[float]], IntArray]:
        """The feature rows of each window's sensors, and the sensor-window of each
        row, from ``chunks`` runs of whole windows that ``run`` turns into rows."""
        if chunks < 1:
            raise ValueError(f"chunks must be at least 1, got {chunks}")
        base = datetime.fromtimestamp(float(data.info.start), UTC)
        slot_seconds = self.slot_seconds(data)
        row_group = np.empty(len(groups.window), dtype=np.int64)
        row_group[np.concatenate(groups.groups)] = np.repeat(
            np.arange(len(groups.groups)), [len(rows) for rows in groups.groups]
        )
        # rows are sorted by slot: one window is contiguous; a chunk is whole windows
        starts = np.concatenate(([0], np.flatnonzero(np.diff(groups.window)) + 1))
        stops = np.append(starts[1:], len(groups.window))
        parts = np.array_split(np.arange(len(starts)), min(chunks, len(starts)))
        work = []
        for part in parts:
            rows = slice(int(starts[part[0]]), int(stops[part[-1]]))
            work.append(
                WindowChunk(
                    slot=data.readings.slot[rows],
                    values=values[rows],
                    packet_order=data.readings.packet_order[rows],
                    lat=data.readings.lat[rows],
                    lon=data.readings.lon[rows],
                    sensor=data.readings.sensor[rows],
                    window=groups.window[rows],
                    group=row_group[rows],
                    sensors=data.sensors,
                    base=base,
                    slot_seconds=slot_seconds,
                    process=process,
                    preprocessor=self.preprocessor,
                    decompose=self.decompose,
                    method=self.method,
                    feature_keys=feature_keys,
                    trusted=trusted,
                )
            )
        done = run(work)
        rows_out = [row for chunk in done for row in chunk.rows]
        return rows_out, np.concatenate([chunk.kept for chunk in done])

    def value_range(
        self, data: SourceReadings, name: str, training: list[FloatArray]
    ) -> tuple[float, float]:
        """The type's metadata range, else the min/max of its clean training values:
        ``uniform`` and the fabricated clip need one."""
        sensors = data.sensors
        known = (
            (sensors.sensor_type == name)
            & np.isfinite(sensors.lower_range)
            & np.isfinite(sensors.upper_range)
        )
        if known.any():
            first = int(np.flatnonzero(known)[0])
            return float(sensors.lower_range[first]), float(sensors.upper_range[first])
        joined = np.concatenate(training)
        return float(joined.min()), float(joined.max())

    def source_label(self, data: SourceReadings, rows: IntArray) -> str:
        """The first source label among these rows, or ""."""
        labels = data.readings.label[rows]
        labelled = labels[labels >= 0]
        return str(data.info.label_names[labelled[0]]) if len(labelled) else ""

    def window_sensors(
        self,
        data: SourceReadings,
        rows: IntArray,
        values: FloatArray,
        base: datetime,
        slot_seconds: float,
    ) -> list[Sensor]:
        """The window's readings as Sensors (faulted values), slot n at
        base + n * slot_seconds."""
        return table_sensors(
            data.sensors,
            base,
            slot_seconds,
            zip(
                data.readings.slot[rows].tolist(),
                values[rows].tolist(),
                data.readings.packet_order[rows].tolist(),
                data.readings.lat[rows].tolist(),
                data.readings.lon[rows].tolist(),
                data.readings.sensor[rows].tolist(),
                strict=True,
            ),
            trusted=False,
        )
