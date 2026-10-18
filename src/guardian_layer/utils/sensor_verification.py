"""Quality checks for sensor readings before they enter a buffer."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

from guardian_layer.utils.schema import Anomalies, Sensor, SensorType


@dataclass(frozen=True, slots=True)
class SensorRule:
    unit: str
    lower: float
    upper: float


@dataclass(frozen=True, slots=True)
class VerificationResult:
    errors: tuple[str, ...] = ()
    anomalies: tuple[Anomalies, ...] = ()

    @property
    def valid(self) -> bool:
        return not self.errors

    @property
    def flagged(self) -> bool:
        return bool(self.anomalies)


SENSOR_RULES: dict[SensorType, SensorRule | None] = {
    SensorType.WATER_LEVEL: SensorRule("cm", 0.0, 300.0),
    SensorType.POWER_LOAD: None,
    SensorType.AIR_QUALITY: None,
}


def verify_sensor(sensor: Sensor) -> VerificationResult:
    """Return every quality error and flag out-of-range readings."""
    errors: list[str] = []
    anomalies: list[Anomalies] = []
    metadata = sensor.metadata

    for field_name in ("sensor_id", "cluster_id", "unit"):
        field_value = getattr(sensor, field_name)
        if not isinstance(field_value, str) or not field_value.strip():
            errors.append(f"{field_name} must not be empty or whitespace")

    finite_value = _is_finite(sensor.value)
    if not finite_value:
        errors.append("value must be finite")

    if not isinstance(sensor.timestamp, datetime):
        errors.append("timestamp must be a valid datetime")
    elif sensor.timestamp > datetime.now(sensor.timestamp.tzinfo):
        errors.append("timestamp must not be in the future")

    sensor_rule: SensorRule | None = None
    if metadata is None:
        errors.append("metadata.type is required for sensor verification")
    else:
        try:
            sensor_type = SensorType(metadata.type)
            sensor_rule = SENSOR_RULES[sensor_type]
        except (TypeError, ValueError):
            errors.append(f"unknown sensor type: {metadata.type!r}")

        if (
            not isinstance(metadata.packet_order, int)
            or isinstance(metadata.packet_order, bool)
            or metadata.packet_order < 0
        ):
            errors.append("packet_order must be a non-negative integer")

        for name, coordinate, minimum, maximum in (
            ("lat", metadata.lat, -90.0, 90.0),
            ("lon", metadata.lon, -180.0, 180.0),
        ):
            if coordinate is not None and (
                not _is_finite(coordinate) or not minimum <= coordinate <= maximum
            ):
                errors.append(
                    f"{name} must be finite and between {minimum:g} and {maximum:g}"
                )

        if (metadata.lat is None) != (metadata.lon is None):
            errors.append("lat and lon must be provided together")

        for name, bound in (
            ("lower_range", metadata.lower_range),
            ("upper_range", metadata.upper_range),
        ):
            if bound is not None and not _is_finite(bound):
                errors.append(f"{name} must be finite")

        if (
            metadata.lower_range is not None
            and metadata.upper_range is not None
            and _is_finite(metadata.lower_range)
            and _is_finite(metadata.upper_range)
            and metadata.upper_range <= metadata.lower_range
        ):
            errors.append("upper_range must be greater than lower_range")

    if (
        metadata is not None
        and sensor_rule is not None
        and sensor.unit != sensor_rule.unit
    ):
        errors.append(f"{metadata.type} unit must be {sensor_rule.unit!r}")

    if finite_value:
        if (
            sensor_rule is not None
            and not sensor_rule.lower <= sensor.value <= sensor_rule.upper
        ):
            anomalies.append(Anomalies.OUT_OF_RANGE)
        if metadata is not None:
            if (
                metadata.lower_range is not None
                and _is_finite(metadata.lower_range)
                and sensor.value < metadata.lower_range
            ):
                anomalies.append(Anomalies.OUT_OF_RANGE)
            if (
                metadata.upper_range is not None
                and _is_finite(metadata.upper_range)
                and sensor.value > metadata.upper_range
            ):
                anomalies.append(Anomalies.OUT_OF_RANGE)

    return VerificationResult(
        errors=tuple(errors),
        anomalies=tuple(dict.fromkeys(anomalies)),
    )


def _is_finite(value: float) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
