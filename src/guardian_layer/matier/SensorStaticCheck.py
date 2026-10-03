from __future__ import annotations

from datetime import datetime
from itertools import pairwise
from typing import TYPE_CHECKING

from ..interface.static_check import StaticCheck
from .sensor import Sensor

if TYPE_CHECKING:
    from .buffer_manegment import BufferManager


class SensorStaticCheck(StaticCheck):
    def __init__(self, cluster: BufferManager):
        self.cluster = cluster

    def sortByTime(self, data: list[Sensor]) -> list[Sensor]:
        if not data:
            return []

        return sorted(
            data,
            key=lambda sensor: sensor.timestamp or datetime.min,
        )

    def checkRange(self, data: Sensor) -> None:
        if data is None:
            return

        metadata = data.metadata

        if metadata is None or data.value is None:
            return

        if metadata.upper_range is not None and data.value > metadata.upper_range:
            raise ValueError(f"Sensor {data.sensor_id}: value too high")

        if metadata.lower_range is not None and data.value < metadata.lower_range:
            raise ValueError(f"Sensor {data.sensor_id}: value too low")

    def checkContinuity(self, data: list[Sensor]) -> None:
        if len(data) < 2:
            return

        max_gap_seconds = 0.6
        sensors_by_id: dict[str | int, list[Sensor]] = {}

        for sensor in data:
            if sensor is None or sensor.sensor_id is None:
                continue
            sensors_by_id.setdefault(sensor.sensor_id, []).append(sensor)

        for sensor_id, sensor_data in sensors_by_id.items():
            if len(sensor_data) < 2:
                continue

            sorted_data = self.sortByTime(sensor_data)

            for previous, current in pairwise(sorted_data):
                previous_timestamp = getattr(previous, "timestamp", None)
                current_timestamp = getattr(current, "timestamp", None)

                if previous_timestamp is None or current_timestamp is None:
                    continue

                gap = (current_timestamp - previous_timestamp).total_seconds()

                if gap > max_gap_seconds:
                    raise ValueError(
                        f"Missing data for sensor {sensor_id}. Gap: {gap:.3f}s"
                    )

    def validateVsSensor(self, data: Sensor) -> None:
        nearby_sensors = self.cluster.get_nearby_sensors(
            sensor=data,
            radius_meters=200,
        )

        if not nearby_sensors:
            return

        nearby_values = [sensor.value for sensor in nearby_sensors]

        average = sum(nearby_values) / len(nearby_values)

        tolerance = 10.0

        difference = abs(data.value - average)

        if difference > tolerance:
            raise ValueError(
                f"Sensor {data.sensor_id} inconsistent with nearby sensors. "
                f"Value={data.value}, "
                f"nearby average={average:.2f}, "
                f"difference={difference:.2f}"
            )
