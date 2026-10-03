from concurrent.futures import Executor
from math import asin, cos, radians, sin, sqrt

from .buffer import SensorBuffer
from .sensor import Sensor
from .SensorPreProcessing import SensorPreProcessing
from .SensorStaticCheck import SensorStaticCheck


class BufferManager:
    """Manage all sensor buffers belonging to one sensor cluster."""

    def __init__(
        self,
        cluster_id: str,
        executor: Executor,
    ) -> None:
        self.cluster_id = cluster_id
        self._executor = executor

        # sensor_id -> SensorBuffer
        self._buffers: dict[str, SensorBuffer] = {}

    def add_sensor(self, sensor: Sensor) -> SensorBuffer:
        """Add a reading to the buffer belonging to its sensor."""

        if sensor.cluster_id != self.cluster_id:
            raise ValueError(
                f"sensor cluster {sensor.cluster_id!r} "
                f"does not match manager cluster {self.cluster_id!r}"
            )

        sensor_id = sensor.sensor_id

        buffer = self._buffers.get(sensor_id)

        if buffer is None:
            buffer = SensorBuffer(
                sensor_id=sensor_id,
                sensor_type=self.cluster_id,
                executor=self._executor,
                static_check=SensorStaticCheck(self),
                preprocessing=SensorPreProcessing(),
            )

            self._buffers[sensor_id] = buffer

        buffer.add(sensor)

        return buffer

    def get_buffer(
        self,
        sensor_id: str,
    ) -> SensorBuffer | None:
        """Return the buffer of one sensor."""
        return self._buffers.get(sensor_id)

    def get_buffers(self) -> list[SensorBuffer]:
        """Return all buffers belonging to this cluster."""
        return list(self._buffers.values())

    def flush_ready_buffers(self) -> None:
        """Flush every sensor buffer whose window is ready."""
        for buffer in self._buffers.values():
            if buffer.should_flush():
                buffer.flush()

    def __len__(self) -> int:
        """Return the number of sensor buffers in the cluster."""
        return len(self._buffers)

    def distance_between_sensors(
        self,
        sensor1: Sensor,
        sensor2: Sensor,
    ) -> float:
        if sensor1.metadata is None or sensor2.metadata is None:
            raise ValueError("Sensor metadata is missing")

        if (
            sensor1.metadata.lat is None
            or sensor1.metadata.lon is None
            or sensor2.metadata.lat is None
            or sensor2.metadata.lon is None
        ):
            raise ValueError("Sensor coordinates are missing")
        lat1 = radians(sensor1.metadata.lat)
        lon1 = radians(sensor1.metadata.lon)
        lat2 = radians(sensor2.metadata.lat)
        lon2 = radians(sensor2.metadata.lon)
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
        c = 2 * asin(sqrt(a))
        earth_radius = 6_371_000
        return earth_radius * c

    def get_nearby_sensors(
        self,
        sensor: Sensor,
        radius_meters: float = 200,
    ) -> list[Sensor]:

        nearby_sensors: list[Sensor] = []

        for buffer in self._buffers.values():
            # Do not compare sensor with itself
            if buffer.sensor_id == sensor.sensor_id:
                continue

            other_sensor = buffer.get_latest()

            if other_sensor is None:
                continue

            try:
                distance = self.distance_between_sensors(
                    sensor,
                    other_sensor,
                )
            except ValueError:
                continue

            if distance <= radius_meters:
                nearby_sensors.append(other_sensor)

        return nearby_sensors
