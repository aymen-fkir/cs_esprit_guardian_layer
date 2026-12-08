"""A long window's rows from its series (#169): today's feature functions, called
in today's order on the arrays, with no Sensor."""

import sys

import numpy as np

from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import LongPreProcess
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.schema import FloatArray, SensorSummary, WindowChunk
from research.shared.arrays.interface import TableColumns
from research.shared.arrays.readings import reading_times
from research.shared.arrays.schema import SensorColumns, SensorWindow, WindowSeries
from research.shared.arrays.series import window_series


class LongColumns(TableColumns):
    """The long tables' rows (long_and_base, or wide_long_window when ``wide``)."""

    def __init__(
        self,
        long_preprocess: LongPreProcess,
        wide: bool,
        extra_methods: tuple[str, ...],
    ) -> None:
        self.long_preprocess = long_preprocess
        self.wide = wide
        self.extra_methods = extra_methods

    def times(self, chunk: WindowChunk) -> FloatArray:
        return reading_times(chunk.base, chunk.slot_seconds, chunk.slot)

    def series(
        self, chunk: WindowChunk, rows: slice, times: FloatArray
    ) -> WindowSeries:
        return window_series(chunk, rows, times, chunk.preprocessor)

    def row_sensors(self, series: WindowSeries) -> list[SensorWindow]:
        return series.long

    def sensor_columns(
        self, series: WindowSeries, chunk: WindowChunk
    ) -> list[SensorColumns]:
        return sensor_columns(series, chunk, self)

    def window_rows(
        self, columns: list[SensorColumns], series: WindowSeries, chunk: WindowChunk
    ) -> list[tuple[int, list[float]]]:
        base_order = [sensor.sensor_id for sensor in series.base]
        return window_rows(
            columns, base_order, self, chunk.preprocessor, chunk.feature_keys
        )


def decoupling_columns(
    long_preprocess: LongPreProcess,
    times: FloatArray,
    raw: FloatArray,
    methods: tuple[str, ...],
) -> dict[str, float]:
    """long_window.long_decoupling's columns from one sensor's long series; a copy,
    so the object path stays the reference the array path is tested against."""
    pre = long_preprocess.preprocessor
    _, grid, filled = long_preprocess.time_grid(times, raw)
    columns = {
        f"lw_{key}": 0.0
        for method in methods
        for key in pre.settings.method_keys[method]
    }
    if filled < pre.settings.min_samples:
        return columns
    robust = pre.robust_z(long_preprocess.clean(grid))
    for method in methods:
        decoupled = pre.scale_free_decoupling(long_preprocess.decompose, method, robust)
        columns |= {f"lw_{key}": value for key, value in decoupled.items()}
    return columns


def base_features(
    sensor: SensorWindow,
    cleaned: FloatArray,
    preprocessor: PreProcess,
    decompose: Decompose,
    method: str,
) -> tuple[dict[str, float], float, float]:
    """process_window's columns of one sensor but the spatial ones, then the mean and
    last of its normalized values (what the spatial ones read); ``cleaned`` is
    ``preprocessor.clean`` of its raw values."""
    times, value_range = sensor.times, sensor.value_range
    values = preprocessor.normalize(sensor.raw, value_range)
    features = {
        **preprocessor.value_features(times, values, value_range is not None),
        **sensor.counters,
        **decompose.caller(method, preprocessor.resample(times, values)),
    }
    features |= preprocessor.cleaned_short_features(decompose, times, cleaned)
    return features, float(values.mean()), float(values[-1])


def own_vector(
    own: dict[str, float], shared: dict[tuple[str, ...], tuple[str, ...]]
) -> tuple[tuple[str, ...], FloatArray]:
    """A sensor's own columns as (keys, values): the keys interned, so every
    window's key tuple points at one copy of each name, one tuple per key set."""
    keys = tuple(map(sys.intern, own))
    return shared.setdefault(keys, keys), np.array(list(own.values()), np.float64)


def sensor_columns(
    series: WindowSeries, chunk: WindowChunk, setup: LongColumns
) -> list[SensorColumns]:
    """Each long sensor's columns, in series.long order; a long sensor with no base
    series raises KeyError, as long_and_base does."""
    pre = chunk.preprocessor
    base = {
        sensor.sensor_id: (
            sensor,
            *base_features(
                sensor, pre.clean(sensor.raw), pre, chunk.decompose, chunk.method
            ),
        )
        for sensor in series.base
    }
    columns = []
    shared: dict[tuple[str, ...], tuple[str, ...]] = {}
    for sensor in series.long:
        window, features, mean, last = base[sensor.sensor_id]
        long_own, slope = setup.long_preprocess.long_features(sensor.times, sensor.raw)
        # today's precedence: the long row's sample_count beats the base one
        own = features | long_own | {"sample_count": float(len(sensor.raw))}
        if setup.wide:
            own |= decoupling_columns(
                setup.long_preprocess, sensor.times, sensor.raw, setup.extra_methods
            )
        own_keys, own_values = own_vector(own, shared)
        columns.append(
            SensorColumns(
                group=sensor.group,
                sensor_id=sensor.sensor_id,
                cluster=sensor.cluster,
                own_keys=own_keys,
                own_values=own_values,
                mean=mean,
                last=last,
                slope=slope,
                lat=window.lat,
                lon=window.lon,
            )
        )
    return columns


def window_rows(
    columns: list[SensorColumns],
    base_order: list[str],
    setup: LongColumns,
    preprocessor: PreProcess,
    feature_keys: tuple[str, ...],
) -> list[tuple[int, list[float]]]:
    """The window's (group, row) pairs in long_and_base's order: neighbour_slopes'
    order (cluster by cluster), the spatial and neighbour columns added."""
    by_id = {column.sensor_id: column for column in columns}
    summaries = [
        SensorSummary(
            sensor_id,
            by_id[sensor_id].cluster,
            by_id[sensor_id].lat,
            by_id[sensor_id].lon,
            by_id[sensor_id].mean,
            by_id[sensor_id].last,
        )
        for sensor_id in base_order
    ]
    spatial = preprocessor.spatial_features(summaries)
    neighbours = setup.long_preprocess.neighbour_slopes(
        {column.sensor_id: column.slope for column in columns},
        {column.sensor_id: column.cluster for column in columns},
    )
    rows = []
    for sensor_id, slopes in neighbours.items():
        column = by_id[sensor_id]
        # the spatial and neighbour keys are no other part's: merged last; a float64
        # gives back the float it stored, so the row is today's
        own = dict(zip(column.own_keys, column.own_values.tolist(), strict=True))
        row = own | spatial[sensor_id] | slopes
        rows.append((column.group, [row[key] for key in feature_keys]))
    return rows
