"""Static-check window evaluation and anomaly-record builder helpers."""

from __future__ import annotations

import math
from datetime import UTC, datetime

from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.pipelines.static_check import StaticCheck
from guardian_layer.utils.schema import Anomalies, AnomalyRecord, Sensor


def anomaly_record(
    sensor_id: str, label: Anomalies | None, reading_id: str | None = None
) -> AnomalyRecord:
    """A record detected now; label None means the sensor is back to normal."""
    return AnomalyRecord(
        device_id=sensor_id,
        reading_id=reading_id,
        label=label,
        detected_at=datetime.now(UTC),
    )


def check_window(
    checker: StaticCheck, preprocessor: PreProcess, readings: list[Sensor]
) -> list[AnomalyRecord]:
    """out_of_range and spoofed_data on one cluster window: one record per hit."""
    by_sensor: dict[str, list[Sensor]] = {}
    for reading in readings:
        by_sensor.setdefault(reading.sensor_id, []).append(reading)

    records: list[AnomalyRecord] = []
    for sensor_id, own in by_sensor.items():
        value_range = preprocessor.resolve_range(own, readings)
        result = checker.out_of_range(own, value_range)
        if value_range is not None and result is Anomalies.OUT_OF_RANGE:
            low, high = value_range
            # out_of_range judges finite values only, so a NaN is never the culprit
            first = next(
                r
                for r in own
                if math.isfinite(r.value) and (r.value < low or r.value > high)
            )
            records.append(
                anomaly_record(sensor_id, Anomalies.OUT_OF_RANGE, first.reading_id)
            )

    for sensor_id, features in preprocessor.spatial_window_features(readings).items():
        if checker.spoofed_data(sensor_id, features) is Anomalies.SPOOFED_DATA:
            records.append(anomaly_record(sensor_id, Anomalies.SPOOFED_DATA))
    return records
