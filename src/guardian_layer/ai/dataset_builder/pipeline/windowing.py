"""Cut readings into the models' windows and compute their features.

The same tumbling windows and feature functions as training
(``LabelledWindows.build``): one window holds every sensor's readings in its time
range, because the spatial features compare each sensor with its peers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta

from guardian_layer.ai.dataset_builder.errors import MissingFeaturesError
from guardian_layer.ai.dataset_builder.schema import Horizon, WindowRow
from guardian_layer.models.dataset import Process
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.schema import Sensor


class WindowFeatures:
    """Readings → one feature row per sensor per whole window."""

    def __init__(
        self,
        preprocessor: PreProcess,
        decompose: Decompose,
        processes: Mapping[Horizon, Process],
    ) -> None:
        self._preprocessor = preprocessor
        self._decompose = decompose
        self._processes = processes  # the feature function of each horizon

    def build(
        self,
        horizon: Horizon,
        readings: list[Sensor],
        *,
        window_seconds: float,
        end_time: datetime,
    ) -> list[WindowRow]:
        """Rows of the windows that end by ``end_time``, in (window_end, sensor) order.

        Windows sit on a fixed UTC grid (multiples of ``window_seconds`` since the
        epoch), so every run cuts the same windows; one still open at ``end_time``
        is left for the next run.
        """
        process = self._processes[horizon]
        rows: list[WindowRow] = []
        for index, window in sorted(self._group(readings, window_seconds).items()):
            start = datetime.fromtimestamp(index * window_seconds, UTC)
            end = start + timedelta(seconds=window_seconds)
            if end > end_time:
                break
            features = process(
                self._preprocessor, self._decompose, self._preprocessor.method, window
            )
            rows.extend(
                WindowRow(
                    sensor_id=sensor_id,
                    window_start=start,
                    window_end=end,
                    features=features[sensor_id],
                )
                for sensor_id in sorted(features)
            )
        return rows

    def validate_features(
        self, rows: list[WindowRow], required_keys: list[str]
    ) -> None:
        """Fail clearly if any row is missing a required feature key."""
        required = set(required_keys)
        for row in rows:
            missing = sorted(required - set(row.features))
            if missing:
                raise MissingFeaturesError(
                    sensor_id=row.sensor_id, window_end=row.window_end, missing=missing
                )

    def _group(
        self, readings: list[Sensor], window_seconds: float
    ) -> dict[int, list[Sensor]]:
        windows: dict[int, list[Sensor]] = {}
        for reading in readings:
            index = math.floor(reading.timestamp.timestamp() / window_seconds)
            windows.setdefault(index, []).append(reading)
        return windows
