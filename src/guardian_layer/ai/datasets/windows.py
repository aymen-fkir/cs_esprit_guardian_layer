"""Labelled sensor-windows with injected faults, from any loader's readings.

``read`` turns a loader's stream into numpy columns once (slow); ``build`` cuts them
into sensor-windows, injects faults with one seed and builds the features (fast).
The targets and the random draws come in the research notebook's order, so Intel Lab
with a seed gives the notebook's dataset.
"""

import math
import re
from array import array
from collections.abc import Callable, Iterable
from datetime import UTC, datetime, timedelta

import numpy as np

from guardian_layer.ai.datasets.common import in_sampled_block
from guardian_layer.ai.datasets.injection import FaultInjector
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import DatasetSettings, get_dataset_settings
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import (
    Anomalies,
    FloatArray,
    IntArray,
    LabeledReading,
    Metadata,
    ReadInfo,
    ReadingColumns,
    Sensor,
    SensorSummary,
    SensorTable,
    SourceReadings,
    WindowDataset,
)

logger = get_logger(__name__)

# the feature builder of one window: sensor_id -> feature key -> value
Process = Callable[
    [PreProcess, Decompose, str, list[Sensor]], dict[str, dict[str, float]]
]


def natural_key(text: str) -> tuple[str | int, ...]:
    """Sort key comparing digit runs as numbers: "2" before "10" (Intel Lab motes)."""
    # a split on a captured group alternates text and digit runs: odd parts are digits
    return tuple(
        int(part) if index % 2 else part
        for index, part in enumerate(re.split(r"(\d+)", text))
    )


# the former PreProcess.process, kept here until the orchestrator chains the
# stages; drop this and call the orchestrator once it exists
def process_window(
    preprocessor: PreProcess, decompose: Decompose, method: str, window: list[Sensor]
) -> dict[str, dict[str, float]]:
    """Map each sensor_id in the window to its features (keys: feature_keys)."""
    unique, counters = preprocessor.deduplicate(preprocessor.finite(window))
    by_sensor: dict[str, list[Sensor]] = {}
    by_cluster: dict[str, list[Sensor]] = {}
    for reading in unique:
        by_sensor.setdefault(reading.sensor_id, []).append(reading)
        by_cluster.setdefault(preprocessor.cluster_key(reading), []).append(reading)

    features: dict[str, dict[str, float]] = {}
    summaries = []
    for sensor_id, readings in by_sensor.items():
        cluster = preprocessor.cluster_key(readings[0])
        value_range = preprocessor.find_range(readings, by_cluster[cluster])
        times, raw = preprocessor.sensor_series(readings)
        values = preprocessor.normalize(raw, value_range)
        features[sensor_id] = {
            **preprocessor.value_features(times, values, value_range is not None),
            **counters[sensor_id],
            **decompose.caller(method, preprocessor.resample(times, values)),
        }
        lat, lon = preprocessor.location(readings)
        summaries.append(
            SensorSummary(
                sensor_id,
                cluster,
                lat,
                lon,
                float(values.mean()),
                float(values[-1]),
            )
        )
    for sensor_id, spatial in preprocessor.spatial_features(summaries).items():
        features[sensor_id].update(spatial)
    return features


def optional(number: float) -> float | None:
    """NaN (how the columns store "none") back to None."""
    return None if math.isnan(number) else number


class LabelledWindows:
    def __init__(
        self, settings: DatasetSettings | None = None, method: str | None = None
    ):
        self.settings = settings or get_dataset_settings()
        self.method = method or get_settings().preprocess.default_method
        self.injector = FaultInjector(self.settings.injection)

    def read(self, source: str, readings: Iterable[LabeledReading]) -> SourceReadings:
        """The source's readings as columns, on its sample-period time grid."""
        s = self.settings.injection
        if source not in s.sample_seconds:
            raise ValueError(
                f"no sample period for source {source!r}: measure it and add it to "
                "datasets.injection.sample_seconds"
            )
        period = s.sample_seconds[source]
        every_hours = s.sample_every_hours.get(source, 1)
        if every_hours > 1 and s.block_hours * 3600 < s.window_slots * period:
            logger.warning(
                "Sampled blocks are shorter than a window: the block edges cut "
                "every window",
                source=source,
                block_hours=s.block_hours,
                window_seconds=s.window_slots * period,
            )
        label_names = [label.value for label in Anomalies]
        label_index = {name: index for index, name in enumerate(label_names)}

        # array.array: 8 bytes a value, where a list of Python floats costs ~32
        time, value, lat, lon = array("d"), array("d"), array("d"), array("d")
        sensor, packet_order = array("q"), array("q")
        label, event = array("b"), array("b")
        ids: dict[str, int] = {}  # sensor_id -> index, first-seen
        # per sensor: cluster_id, unit, type, lower_range, upper_range
        info: list[tuple[str, str, str, float, float]] = []
        kept = 0
        for reading in readings:
            moment = reading.sensor.timestamp.timestamp()
            # the rule the biggest loaders already apply to raw lines
            if not in_sampled_block(moment, every_hours, s.block_hours):
                continue
            if kept == s.max_readings:  # the safety net, counted after sampling
                logger.warning(
                    "Stopped reading at max_readings",
                    source=source,
                    max_readings=s.max_readings,
                )
                break
            kept += 1
            meta = reading.sensor.metadata
            if meta is None:  # every loader sets it: packet_order and type live there
                raise ValueError(
                    f"{source}: reading without metadata: {reading.sensor.sensor_id}"
                )
            index = ids.setdefault(reading.sensor.sensor_id, len(ids))
            if index == len(info):
                info.append(
                    (
                        reading.sensor.cluster_id,
                        reading.sensor.unit,
                        meta.type,
                        math.nan if meta.lower_range is None else meta.lower_range,
                        math.nan if meta.upper_range is None else meta.upper_range,
                    )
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
            raise ValueError(
                f"{source}: no reading (empty source, or none in the sampled hours)"
            )

        times, sensors = np.asarray(time), np.asarray(sensor)
        names = list(ids)
        fast = self.fast_sensors(times, sensors, s.fast_sensor_share * period)
        if fast:
            logger.warning(
                "Dropped sensors faster than their source's sample period",
                source=source,
                sensors=[names[index] for index in fast],
            )
        keep = ~np.isin(sensors, fast)
        if not keep.any():
            raise ValueError(f"{source}: no reading left after dropping fast sensors")

        # renumber the sensors by (station in natural order, type first-seen), so the
        # sensor index is the notebook's (mote, type) target rank
        stations = [
            sensor_id.partition(":")[2].removesuffix(":" + info[index][2])
            for index, sensor_id in enumerate(names)
        ]
        dropped = set(fast)
        alive = [index for index in range(len(names)) if index not in dropped]
        type_rank = {
            kind: rank
            for rank, kind in enumerate(
                dict.fromkeys(info[index][2] for index in alive)
            )
        }
        ranked = sorted(
            alive,
            key=lambda index: (natural_key(stations[index]), type_rank[info[index][2]]),
        )
        rank = np.full(len(names), -1, dtype=np.int64)
        rank[ranked] = np.arange(len(ranked))

        # stations numbered in the same natural order, for the row sort below
        station_rank = {
            name: number
            for number, name in enumerate(dict.fromkeys(stations[i] for i in ranked))
        }
        row_station = np.array([station_rank[stations[i]] for i in ranked])

        times, sensors = times[keep], rank[sensors[keep]]
        start = float(times.min())
        slot = np.round((times - start) / period).astype(np.int64)
        # rows by (slot, station, time, loader order): the notebook's (slot, mote)
        # order, so a station reporting twice in one slot gives all the types of its
        # first row, then of its second, as to_messages did. The target and group
        # order come from the sensor index in build, not from this sort.
        rows = np.lexsort((np.arange(len(times)), times, row_station[sensors], slot))

        def per_reading(column: "array[float] | array[int]") -> np.ndarray:
            return np.asarray(column)[keep][rows]

        def per_sensor(field: int) -> np.ndarray:
            return np.array([info[index][field] for index in ranked])

        return SourceReadings(
            readings=ReadingColumns(
                slot=slot[rows],
                value=per_reading(value),
                packet_order=per_reading(packet_order),
                lat=per_reading(lat),
                lon=per_reading(lon),
                label=per_reading(label),
                event=per_reading(event).astype(np.bool_),
                sensor=sensors[rows],
            ),
            sensors=SensorTable(
                sensor_id=np.array([names[index] for index in ranked], dtype=np.str_),
                cluster_id=per_sensor(0).astype(np.str_),
                unit=per_sensor(1).astype(np.str_),
                sensor_type=per_sensor(2).astype(np.str_),
                station=np.array([stations[index] for index in ranked], dtype=np.str_),
                lower_range=per_sensor(3).astype(np.float64),
                upper_range=per_sensor(4).astype(np.float64),
            ),
            info=ReadInfo(
                source=np.array(source, dtype=np.str_),
                start=np.array(start, dtype=np.float64),
                sample_seconds=np.array(period, dtype=np.float64),
                every_hours=np.array(every_hours, dtype=np.int64),
                block_hours=np.array(s.block_hours, dtype=np.int64),
                label_names=np.array(label_names, dtype=np.str_),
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
    ) -> WindowDataset:
        """One feature row per sensor-window, after injecting faults with this seed."""
        s = self.settings.injection
        min_samples = get_settings().preprocess.min_samples
        if kinds is None:
            kinds = (*s.fault_kinds, *s.fabricated_kinds)
        source = str(data.info.source)
        preprocessor, decompose = PreProcess(self.method), Decompose()
        if feature_keys is None:
            feature_keys = preprocessor.feature_keys(self.method)

        # a sensor-window is the rows of one (window, sensor), in time
        # order; the sensor index is its target rank, so groups come in target order
        window = data.readings.slot // s.window_slots
        keys = window * len(data.sensors.sensor_id) + data.readings.sensor
        order = np.argsort(keys, kind="stable")
        starts = np.concatenate(([0], np.flatnonzero(np.diff(keys[order])) + 1))
        groups = np.split(order, starts[1:])
        group_window = window[order[starts]]
        group_sensor = data.readings.sensor[order[starts]]
        group_type = data.sensors.sensor_type[group_sensor]
        real = np.logical_or.reduceat(data.readings.label[order] >= 0, starts)
        event = (
            np.logical_or.reduceat(data.readings.event[order], starts) & ~real
        )  # real beats event
        clean = ~real & ~event
        sizes = np.diff(np.concatenate((starts, [len(order)])))
        eligible = clean & (sizes >= min_samples)
        if not eligible.any():  # np.quantile of nothing fails unclearly
            raise ValueError(
                f"{source}: no clean sensor-window with {min_samples}+ readings"
            )

        # split at a quantile of the start slots of the eligible
        # (window, station) pairs, each counted once, as the notebook counts a mote
        _, station = np.unique(data.sensors.station, return_inverse=True)
        pair_count = int(station.max()) + 1
        pairs = np.unique(
            group_window[eligible] * pair_count + station[group_sensor[eligible]]
        )
        split = float(np.quantile(pairs // pair_count * s.window_slots, s.train_share))
        train = group_window * s.window_slots < split

        # spreads and fallback ranges from the clean training sensor-windows only
        training: dict[str, list[FloatArray]] = {}
        for g in np.flatnonzero(clean & train):
            training.setdefault(str(group_type[g]), []).append(
                data.readings.value[groups[g]]
            )
        spreads = self.injector.within_window_spreads(training)
        ranges = {
            name: self.value_range(data, name, arrays)
            for name, arrays in training.items()
        }

        # a type with no clean training window has no spread or range;
        # dropped before any random draw so the draws of the others stay the same
        missing = sorted(set(group_type[eligible].tolist()) - training.keys())
        if missing:
            logger.warning(
                "Not injecting types with no clean training window",
                source=source,
                types=missing,
            )
        targets = [int(g) for g in np.flatnonzero(eligible) if group_type[g] in ranges]
        values, applied = self.injector.inject(
            data.readings.value,
            [groups[g] for g in targets],
            [str(group_type[g]) for g in targets],
            spreads,
            ranges,
            np.random.default_rng(seed),
            kinds,
        )
        kind = [
            "real_fault" if r else "event" if e else ""
            for r, e in zip(real, event, strict=True)
        ]
        out_of_range = np.zeros(len(groups), dtype=np.bool_)
        for g, applied_kind in zip(targets, applied, strict=True):
            if applied_kind:
                kind[g] = applied_kind
                low, high = ranges[str(group_type[g])]
                faulted = values[groups[g]]
                out_of_range[g] = bool(((faulted < low) | (faulted > high)).any())

        base = datetime.fromtimestamp(float(data.info.start), UTC)
        sensor_ids = data.sensors.sensor_id.tolist()
        rows: list[list[float]] = []
        kept: list[int] = []  # the sensor-window of each output row
        # rows are sorted by slot and groups by window: one window is contiguous in both
        row_windows = np.split(
            np.arange(len(window)), np.flatnonzero(np.diff(window)) + 1
        )
        group_windows = np.split(
            np.arange(len(groups)), np.flatnonzero(np.diff(group_window)) + 1
        )
        for window_rows, members in zip(row_windows, group_windows, strict=True):
            by_id = {sensor_ids[group_sensor[g]]: int(g) for g in members}
            sensors = self.window_sensors(data, window_rows, values, base)
            for sensor_id, features in process(
                preprocessor, decompose, self.method, sensors
            ).items():
                kept.append(by_id[sensor_id])
                rows.append([features[key] for key in feature_keys])

        out = np.array(kept, dtype=np.int64)
        kind_column = np.array([kind[g] for g in out], dtype=np.str_)
        return WindowDataset(
            features=np.array(rows, dtype=np.float64).reshape(
                len(out), len(feature_keys)
            ),
            label=np.isin(kind_column, kinds),
            kind=kind_column,
            sensor_type=group_type[out],
            real_fault=real[out],
            event=event[out],
            source_label=np.array(
                [self.source_label(data, groups[g]) for g in out], dtype=np.str_
            ),
            train=train[out],
            out_of_range=out_of_range[out],
            sensor_id=data.sensors.sensor_id[group_sensor[out]],
            window=group_window[out],
            dataset=np.full(len(out), source),
            spreads=spreads,
        )

    def value_range(
        self, data: SourceReadings, name: str, training: list[FloatArray]
    ) -> tuple[float, float]:
        """The type's metadata range, else the min/max of its clean training values:
        ``uniform`` and the fabricated clip need one."""
        known = (
            (data.sensors.sensor_type == name)
            & np.isfinite(data.sensors.lower_range)
            & np.isfinite(data.sensors.upper_range)
        )
        if known.any():
            first = int(np.flatnonzero(known)[0])
            return float(data.sensors.lower_range[first]), float(
                data.sensors.upper_range[first]
            )
        joined = np.concatenate(training)
        return float(joined.min()), float(joined.max())

    def source_label(self, data: SourceReadings, rows: IntArray) -> str:
        """The first source label among these rows, or ""."""
        labels = data.readings.label[rows]
        labelled = labels[labels >= 0]
        return str(data.info.label_names[labelled[0]]) if len(labelled) else ""

    def window_sensors(
        self, data: SourceReadings, rows: IntArray, values: FloatArray, base: datetime
    ) -> list[Sensor]:
        """The window's readings as Sensors (faulted values), slot n at base + n s."""
        sensors: list[Sensor] = []
        for slot, value, order, lat, lon, index in zip(
            data.readings.slot[rows].tolist(),
            values[rows].tolist(),
            data.readings.packet_order[rows].tolist(),
            data.readings.lat[rows].tolist(),
            data.readings.lon[rows].tolist(),
            data.readings.sensor[rows].tolist(),
            strict=True,
        ):
            sensors.append(
                Sensor(
                    sensor_id=str(data.sensors.sensor_id[index]),
                    cluster_id=str(data.sensors.cluster_id[index]),
                    value=value,
                    unit=str(data.sensors.unit[index]),
                    timestamp=base + timedelta(seconds=slot),
                    metadata=Metadata(
                        lat=optional(lat),
                        lon=optional(lon),
                        packet_order=order,
                        type=str(data.sensors.sensor_type[index]),
                        lower_range=optional(float(data.sensors.lower_range[index])),
                        upper_range=optional(float(data.sensors.upper_range[index])),
                    ),
                )
            )
        return sensors
