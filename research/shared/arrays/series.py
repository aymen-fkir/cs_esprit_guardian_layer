"""One window's per-sensor series from a chunk's arrays (#169): what
windows.window_series and the long rows' unique_readings give, with no Sensor."""

import numpy as np

from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.schema import (
    BoolArray,
    FloatArray,
    IntArray,
    SensorTable,
    WindowChunk,
)
from research.shared.arrays.readings import deduplicate_orders, first_arrivals
from research.shared.arrays.schema import SensorWindow, WindowSeries


def by_sensor(picked: IntArray, sensor: IntArray) -> list[IntArray]:
    """The picked rows of each sensor in arrival order, sensors in the order of their
    first picked row."""
    ordered = picked[np.argsort(sensor[picked], kind="stable")]
    _, starts = np.unique(sensor[ordered], return_index=True)
    parts = np.split(ordered, starts[1:]) if len(ordered) else []
    firsts = np.array([part[0] for part in parts], dtype=np.int64)
    return [parts[index] for index in np.argsort(firsts).tolist()]


def time_sorted(rows: IntArray, when: FloatArray, order: IntArray) -> IntArray:
    """sensor_series' sort: by time, ties in sending order."""
    return rows[np.lexsort((order[rows], when[rows]))]


def valid_ranges(table: SensorTable) -> BoolArray:
    """find_range's test of each sensor's range: finite bounds, high above low."""
    low, high = table.lower_range, table.upper_range
    return np.isfinite(low) & np.isfinite(high) & (high > low)


def sensor_range(
    table: SensorTable, valid: BoolArray, sensor: int, peers: list[int]
) -> tuple[float, float] | None:
    """find_range: the sensor's own range, else the first valid one of its cluster's
    sensors in arrival order, else None."""
    for candidate in (sensor, *peers):
        if valid[candidate]:
            return float(table.lower_range[candidate]), float(
                table.upper_range[candidate]
            )
    return None


def sensor_location(
    lat: FloatArray, lon: FloatArray
) -> tuple[float | None, float | None]:
    """location: the first pair in range, in arrival order (NaN fails the bounds)."""
    inside = (np.abs(lat) <= 90.0) & (np.abs(lon) <= 180.0)
    if not inside.any():
        return None, None
    first = int(np.argmax(inside))
    return float(lat[first]), float(lon[first])


def window_series(
    chunk: WindowChunk, rows: slice, times: FloatArray, preprocessor: PreProcess
) -> WindowSeries:
    """The window's base series (finite, deduplicated) and long series (finite, one
    reading per sensor and time); ``times`` are the chunk's reading_times."""
    return WindowSeries(
        base=base_series(chunk, rows, times, preprocessor),
        long=unique_series(chunk, rows, times),
    )


def base_series(
    chunk: WindowChunk, rows: slice, times: FloatArray, preprocessor: PreProcess
) -> list[SensorWindow]:
    """windows.window_series of the window: finite, deduplicated, each sensor's
    readings by time, sensors in first surviving arrival order."""
    table, settings = chunk.sensors, preprocessor.settings
    sensor, order = chunk.sensor[rows], chunk.packet_order[rows]
    values, when, group = chunk.values[rows], times[rows], chunk.group[rows]
    lat, lon = chunk.lat[rows], chunk.lon[rows]
    finite = np.flatnonzero(np.isfinite(values))
    kept, counters = deduplicate_orders(
        sensor[finite],
        order[finite],
        tuple(settings.counter_keys),
        settings.max_jump,
        settings.out_of_order_tolerance,
    )
    base_parts = by_sensor(finite[kept], sensor)
    base_sensors = [int(sensor[part[0]]) for part in base_parts]
    peers: dict[str, list[int]] = {}  # each cluster's sensors, first arrival first
    for index in base_sensors:
        peers.setdefault(str(table.cluster_id[index]), []).append(index)
    valid = valid_ranges(table)
    base = []
    for index, part in zip(base_sensors, base_parts, strict=True):
        cluster = str(table.cluster_id[index])
        ordered = time_sorted(part, when, order)
        sensor_lat, sensor_lon = sensor_location(lat[part], lon[part])
        base.append(
            SensorWindow(
                sensor=index,
                group=int(group[part[0]]),
                sensor_id=str(table.sensor_id[index]),
                cluster=cluster,
                times=when[ordered],
                raw=values[ordered],
                counters=counters[index],
                value_range=sensor_range(table, valid, index, peers[cluster]),
                lat=sensor_lat,
                lon=sensor_lon,
            )
        )
    return base


def unique_series(
    chunk: WindowChunk, rows: slice, times: FloatArray
) -> list[SensorWindow]:
    """The long rows' unique_readings of the window: finite, the first reading of
    each sensor and time, sensors in first finite arrival order."""
    table = chunk.sensors
    sensor, order = chunk.sensor[rows], chunk.packet_order[rows]
    values, when, group = chunk.values[rows], times[rows], chunk.group[rows]
    finite = np.flatnonzero(np.isfinite(values))
    unique = finite[first_arrivals(sensor[finite], when[finite].view(np.int64))]
    long = []
    for part in by_sensor(unique, sensor):
        index = int(sensor[part[0]])
        ordered = time_sorted(part, when, order)
        long.append(
            SensorWindow(
                sensor=index,
                group=int(group[part[0]]),
                sensor_id=str(table.sensor_id[index]),
                cluster=str(table.cluster_id[index]),
                times=when[ordered],
                raw=values[ordered],
                counters={},
                value_range=None,
                lat=None,
                lon=None,
            )
        )
    return long
