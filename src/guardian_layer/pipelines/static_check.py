"""Static checks for #55: the anomaly labels that rules can give without the model.

One class, ``StaticCheck``: one method per label, each answering for one sensor's
window with its ``Anomalies`` label or ``CheckResult.PASS``. Chaining them with the
model is left to the orchestrator.
"""

import math
from datetime import UTC, datetime

from guardian_layer.utils.config import StaticCheckSettings, get_settings
from guardian_layer.utils.schema import Anomalies, CheckResult, Sensor


class StaticCheck:
    """Rule checks on one sensor's window; a check never raises on its content."""

    def __init__(self, settings: StaticCheckSettings | None = None) -> None:
        self.settings = settings or get_settings().static_check

    def seconds(self, timestamp: datetime) -> float:
        """Seconds since the epoch; no offset means UTC, as in PreProcess."""
        if timestamp.tzinfo is None:  # else Python reads it as the machine's local time
            timestamp = timestamp.replace(tzinfo=UTC)
        return timestamp.timestamp()

    def out_of_range(
        self, readings: list[Sensor], value_range: tuple[float, float] | None
    ) -> Anomalies | CheckResult:
        """Anomalies.OUT_OF_RANGE: a finite value lies outside the sensor's range.

        ``value_range`` is what PreProcess.find_range returns; None skips the check
        (PASS).
        """
        if value_range is None:
            return CheckResult.PASS
        low, high = value_range
        outside = any(
            math.isfinite(reading.value)
            and (reading.value < low or reading.value > high)
            for reading in readings
        )
        return Anomalies.OUT_OF_RANGE if outside else CheckResult.PASS

    def sensor_is_down(
        self, readings: list[Sensor], window_end: datetime
    ) -> Anomalies | CheckResult:
        """Anomalies.SENSOR_IS_DOWN: no finite reading lately (down_after_seconds)."""
        newest = max(
            (
                self.seconds(reading.timestamp)
                for reading in readings
                if math.isfinite(reading.value)
            ),
            default=None,
        )
        if newest is None:  # nothing usable in the whole window
            return Anomalies.SENSOR_IS_DOWN
        silence = self.seconds(window_end) - newest
        if silence > self.settings.down_after_seconds:
            return Anomalies.SENSOR_IS_DOWN
        return CheckResult.PASS

    def spoofed_data(self, features: dict[str, float]) -> Anomalies | CheckResult:
        """Anomalies.SPOOFED_DATA: the sensor's mean sits far from its neighbours'.

        ``features`` is the sensor's row from PreProcess. Skipped (PASS) without a
        range or with too few neighbours.
        """
        # without a range each sensor is z-scored inside its own window, so every
        # mean is about 0 and the delta says nothing
        if features.get("has_range", 0.0) != 1.0:
            return CheckResult.PASS
        if features.get("neighbor_count", 0.0) < self.settings.min_neighbors:
            return CheckResult.PASS
        # shortcut: a fixed delta catches gross spoofs only, move spoofed_data into the
        # model's classes if subtle ones matter
        delta = features.get("spatial_delta_mean", 0.0)
        if abs(delta) > self.settings.spoof_delta:  # NaN compares False
            return Anomalies.SPOOFED_DATA
        return CheckResult.PASS
