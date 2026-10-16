"""Static checks for #55: the anomaly labels that rules can give without the model.

One class, ``StaticCheck``: one method per label, each answering for one sensor's
window with its ``Anomalies`` label, ``CheckResult.PASS`` (checked, nothing wrong) or
``CheckResult.NOT_CHECKED`` (could not check). Chaining them with the model is left to
the orchestrator. Compare results with ``is``: every value is a non-empty string, so
``if check(...)`` is always true.
"""

import math
from datetime import datetime

from guardian_layer.utils.config import StaticCheckSettings, get_settings
from guardian_layer.utils.helpers import epoch_seconds
from guardian_layer.utils.schema import Anomalies, CheckResult, Sensor


class StaticCheck:
    """Rule checks on one sensor's window; a check never raises on its content."""

    def __init__(self, settings: StaticCheckSettings | None = None) -> None:
        self.settings = settings or get_settings().static_check

    def out_of_range(
        self, readings: list[Sensor], value_range: tuple[float, float] | None
    ) -> Anomalies | CheckResult:
        """Anomalies.OUT_OF_RANGE: a finite value lies outside the sensor's range.

        ``value_range`` is what PreProcess.find_range returns. NOT_CHECKED without a
        finite range or without a finite value to judge.
        """
        if value_range is None:
            return CheckResult.NOT_CHECKED
        low, high = value_range
        # a NaN bound makes every comparison False: the check would pass anything
        if not (math.isfinite(low) and math.isfinite(high)):
            return CheckResult.NOT_CHECKED
        values = [r.value for r in readings if math.isfinite(r.value)]
        if not values:
            return CheckResult.NOT_CHECKED
        outside = any(value < low or value > high for value in values)
        return Anomalies.OUT_OF_RANGE if outside else CheckResult.PASS

    def sensor_is_down(
        self, readings: list[Sensor], window_end: datetime
    ) -> Anomalies | CheckResult:
        """Anomalies.SENSOR_IS_DOWN: no finite reading lately (down_after_seconds).

        Readings dated after the window end (plus future_tolerance_seconds) are
        ignored, so one wrong clock cannot hide an outage.
        """
        end = epoch_seconds(window_end)
        latest_allowed = end + self.settings.future_tolerance_seconds
        times = [
            epoch_seconds(reading.timestamp)
            for reading in readings
            if math.isfinite(reading.value)
        ]
        newest = max((t for t in times if t <= latest_allowed), default=None)
        if newest is None:  # nothing usable in the whole window
            return Anomalies.SENSOR_IS_DOWN
        silence = end - newest
        if silence > self.settings.down_after_seconds:
            return Anomalies.SENSOR_IS_DOWN
        return CheckResult.PASS

    def feature(self, features: dict[str, float], key: str) -> float | None:
        """A finite number from the row; None if missing, NaN or not a number."""
        value = features.get(key)
        if isinstance(value, int | float) and math.isfinite(value):
            return float(value)
        return None

    def spoofed_data(
        self, sensor_id: str, features: dict[str, float]
    ) -> Anomalies | CheckResult:
        """Anomalies.SPOOFED_DATA: the sensor's mean sits far from its neighbours'.

        ``features`` is the sensor's row from PreProcess. NOT_CHECKED without a range,
        with too few neighbours, or when a feature it reads is missing or not finite.
        """
        # without a range each sensor is z-scored inside its own window, so every
        # mean is about 0 and the delta says nothing
        if self.feature(features, "has_range") != 1.0:
            return CheckResult.NOT_CHECKED
        neighbors = self.feature(features, "neighbor_count")
        if neighbors is None or neighbors < self.settings.min_neighbors:
            return CheckResult.NOT_CHECKED
        delta = self.feature(features, "spatial_delta_mean")
        if delta is None:  # a NaN delta would compare False and look clean
            return CheckResult.NOT_CHECKED
        # shortcut: a fixed delta catches gross spoofs only, move spoofed_data into the
        # model's classes if subtle ones matter
        if abs(delta) > self.settings.spoof_delta:
            return Anomalies.SPOOFED_DATA
        return CheckResult.PASS
