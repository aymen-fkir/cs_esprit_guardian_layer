"""A short window's rows from its series (#169): wide_window's columns, called in
today's order on the arrays, with no Sensor."""

from collections.abc import Callable

from guardian_layer.utils.schema import FloatArray, SensorSummary, WindowChunk
from research.shared.arrays.columns import base_features, own_vector
from research.shared.arrays.interface import TableColumns
from research.shared.arrays.readings import reading_times
from research.shared.arrays.schema import SensorColumns, SensorWindow, WindowSeries
from research.shared.arrays.series import base_series

# a section 10 filter (short_window.CLEAN_REGISTRY): raw values in, filtered out
CleanFilter = Callable[[FloatArray], FloatArray]


class ShortColumns(TableColumns):
    """The short tables' rows: wide_window's, or whole_second_window's on times cut
    to whole seconds. ``clean_filter``: the section 10 filter the candidate columns
    read (None: ``preprocessor.clean``, as wide_window without ``clean``)."""

    def __init__(
        self,
        clean_filter: CleanFilter | None,
        whole_second: bool,
        methods: tuple[str, ...],
    ) -> None:
        self.clean_filter = clean_filter
        self.whole_second = whole_second
        self.methods = methods  # the candidate decouplings: common.methods[1:]

    def times(self, chunk: WindowChunk) -> FloatArray:
        return reading_times(
            chunk.base, chunk.slot_seconds, chunk.slot, self.whole_second
        )

    def series(
        self, chunk: WindowChunk, rows: slice, times: FloatArray
    ) -> WindowSeries:
        return WindowSeries(
            base=base_series(chunk, rows, times, chunk.preprocessor), long=[]
        )

    def row_sensors(self, series: WindowSeries) -> list[SensorWindow]:
        return series.base

    def sensor_columns(
        self, series: WindowSeries, chunk: WindowChunk
    ) -> list[SensorColumns]:
        pre = chunk.preprocessor
        columns = []
        shared: dict[tuple[str, ...], tuple[str, ...]] = {}
        for sensor in series.base:
            cleaned = pre.clean(sensor.raw)
            features, mean, last = base_features(
                sensor, cleaned, pre, chunk.decompose, chunk.method
            )
            # wide_window's precedence: the candidate columns beat the short ones
            own = features | self.candidate_columns(sensor, cleaned, chunk)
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
                    slope=0.0,
                    lat=sensor.lat,
                    lon=sensor.lon,
                )
            )
        return columns

    def candidate_columns(
        self, sensor: SensorWindow, cleaned: FloatArray, chunk: WindowChunk
    ) -> dict[str, float]:
        """wide_window's candidate columns of one sensor, in its order; a copy, so
        the object path stays the reference the arrays are tested against."""
        pre, times = chunk.preprocessor, sensor.times
        filtered = self.clean_filter is not None
        values = self.clean_filter(sensor.raw) if self.clean_filter else cleaned
        columns: dict[str, float] = {}
        for prefix, scaled in (
            ("z_", pre.normalize(values, None)),
            ("rz_", pre.robust_z(values)),
        ):
            features = pre.value_features(times, scaled, False)
            columns |= {prefix + key: value for key, value in features.items()}
        # with no filter the short features hold the shape and native_method's
        # decoupling of the same cleaned series already
        if filtered:
            columns |= pre.shape_features(values)
        native = pre.settings.native_method
        for method in self.methods:
            if filtered or method != native:
                columns |= pre.native_decoupling(chunk.decompose, method, times, values)
        return columns

    def window_rows(
        self, columns: list[SensorColumns], series: WindowSeries, chunk: WindowChunk
    ) -> list[tuple[int, list[float]]]:
        """process_window's rows in its order (the base order), with the spatial
        columns, which read the whole window."""
        spatial = chunk.preprocessor.spatial_features(
            [
                SensorSummary(c.sensor_id, c.cluster, c.lat, c.lon, c.mean, c.last)
                for c in columns
            ]
        )
        rows = []
        for column in columns:
            own = dict(zip(column.own_keys, column.own_values.tolist(), strict=True))
            row = own | spatial[column.sensor_id]
            rows.append((column.group, [row[key] for key in chunk.feature_keys]))
        return rows
