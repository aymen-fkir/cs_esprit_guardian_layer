from __future__ import annotations

from datetime import datetime
from itertools import pairwise
from typing import TYPE_CHECKING

from guardian_layer.utils.schema import Sensor

from .interface.static_check_interface import StaticCheck

if TYPE_CHECKING:
    from guardian_layer.managers.buffer_manger import BufferManager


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

    def checkRange(self, data: Sensor) -> bool:
        if data is None:
            return False

        metadata = data.metadata

        if (
            (metadata is None or data.value is None)
            or (metadata.upper_range is not None and data.value > metadata.upper_range)
            or (metadata.lower_range is not None and data.value < metadata.lower_range)
            or (metadata.upper_range is None and metadata.lower_range is None)
        ):
            return False

        return True

    def checkContinuity(self, data: list[Sensor]) -> bool:
        if len(data) < 2:
            return True

        max_gap_seconds = 0.6
        sensors_by_id: dict[str | int, list[Sensor]] = {}

        for sensor in data:
            if sensor is None or sensor.sensor_id is None:
                continue
            sensors_by_id.setdefault(sensor.sensor_id, []).append(sensor)

        for _sensor_id, sensor_data in sensors_by_id.items():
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
                    return False

        return True

    def validateVsSensor(self, data: Sensor) -> bool:
        nearby_sensors = self.cluster.get_nearby_sensors(
            sensor=data,
            radius_meters=200,
        )

        if not nearby_sensors:
            return True

        nearby_values = [sensor.value for sensor in nearby_sensors]

        average = sum(nearby_values) / len(nearby_values)

        tolerance = 10.0

        difference = abs(data.value - average)

        if difference > tolerance:
            return False

        return True
