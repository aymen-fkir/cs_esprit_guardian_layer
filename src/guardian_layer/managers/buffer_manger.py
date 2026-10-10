import time
from datetime import UTC, datetime
from math import asin, cos, radians, sin, sqrt

from guardian_layer.managers.interface.manager_interface import ManagerInterface
from guardian_layer.pipelines.preprocess import SensorPreProcessing
from guardian_layer.pipelines.static_check import SensorStaticCheck
from guardian_layer.utils.schema import Ack, Buffer, Cluster, Sensor


class BufferManager(ManagerInterface):
    """Manage all buffers belonging to one sensor cluster."""

    WINDOW_SECONDS = 20
    SLIDE_SECONDS = 10

    def __init__(self, cluster_id: str) -> None:
        self.cluster_id = cluster_id

        self.cluster = Cluster(
            id=cluster_id,
            sensor_type=cluster_id,
        )

        self.static_check = SensorStaticCheck(self)
        self.preprocessing = SensorPreProcessing()

        # Timing information keyed by sensor_id
        self._arrival_times: dict[str, list[float]] = {}
        self._next_flush_at: dict[str, float] = {}

    def add_sensor(self, sensor: Sensor) -> Buffer | None:
        """Validate and store a sensor reading in its buffer."""

        if sensor.cluster_id != self.cluster_id:
            return None

        if not self.static_check.checkRange(sensor):
            return None

        if not self.static_check.validateVsSensor(sensor):
            return None

        sensor_id = sensor.sensor_id
        now = datetime.now(UTC)
        arrival_time = time.monotonic()

        buffer = self.cluster.buffers.get(sensor_id)

        if buffer is None:
            buffer = Buffer(
                id=sensor_id,
                sensor_id=sensor_id,
                readings=(sensor,),
                last_update=now,
            )

            self.cluster.buffers[sensor_id] = buffer

            self._arrival_times[sensor_id] = [arrival_time]

            self._next_flush_at[sensor_id] = arrival_time + self.WINDOW_SECONDS

        else:
            buffer.readings = (*buffer.readings, sensor)
            buffer.last_update = now

            self._arrival_times[sensor_id].append(arrival_time)

        self.cluster.last_update = now

        return buffer

    def get_buffer(self, sensor_id: str) -> Buffer | None:
        """Return the buffer belonging to a sensor."""
        return self.cluster.buffers.get(sensor_id)

    def get_buffers(self) -> list[Buffer]:
        """Return all buffers in the cluster."""
        return list(self.cluster.buffers.values())

    def get_cluster(self) -> Cluster:
        """Return the cluster dataclass."""
        return self.cluster

    def flush_ready_buffers(self) -> None:
        """Process ready windows and retain the latest 10 seconds."""

        now = time.monotonic()

        for sensor_id, buffer in self.cluster.buffers.items():
            next_flush = self._next_flush_at.get(sensor_id)

            if next_flush is None or now < next_flush:
                continue

            if not buffer.readings:
                self._next_flush_at[sensor_id] = now + self.SLIDE_SECONDS
                continue

            window = Buffer(
                id=buffer.id,
                sensor_id=buffer.sensor_id,
                readings=buffer.readings,
                last_update=buffer.last_update,
            )

            cutoff = now - self.SLIDE_SECONDS

            retained = [
                (timestamp, reading)
                for timestamp, reading in zip(
                    self._arrival_times[sensor_id],
                    buffer.readings,
                    strict=True,
                )
                if timestamp >= cutoff
            ]

            buffer.readings = tuple(reading for _, reading in retained)

            self._arrival_times[sensor_id] = [timestamp for timestamp, _ in retained]

            self._next_flush_at[sensor_id] = now + self.SLIDE_SECONDS

            # Process directly without threads
            self._process_window(sensor_id, window)

    def _process_window(
        self,
        sensor_id: str,
        window: Buffer,
    ) -> None:
        """Process sensor readings synchronously."""

        sorted_window = self.static_check.sortByTime(list(window.readings))

        self.static_check.checkContinuity(sorted_window)

        print(f"Processing sensor {sensor_id}: {len(sorted_window)} readings")

    def __len__(self) -> int:
        return self.cluster.length

    def distance_between_sensors(
        self,
        sensor1: Sensor,
        sensor2: Sensor,
    ) -> float | None:

        if sensor1.metadata is None or sensor2.metadata is None:
            return None

        if (
            sensor1.metadata.lat is None
            or sensor1.metadata.lon is None
            or sensor2.metadata.lat is None
            or sensor2.metadata.lon is None
        ):
            return None

        lat1 = radians(sensor1.metadata.lat)
        lon1 = radians(sensor1.metadata.lon)
        lat2 = radians(sensor2.metadata.lat)
        lon2 = radians(sensor2.metadata.lon)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2

        c = 2 * asin(sqrt(a))

        return 6_371_000 * c

    def get_nearby_sensors(
        self,
        sensor: Sensor,
        radius_meters: float = 200,
    ) -> list[Sensor]:

        nearby_sensors = []

        latest_readings = [
            buffer.readings[-1]
            for buffer in self.cluster.buffers.values()
            if buffer.sensor_id != sensor.sensor_id and buffer.readings
        ]

        for other_sensor in latest_readings:
            distance = self.distance_between_sensors(
                sensor,
                other_sensor,
            )

            if distance is not None and distance <= radius_meters:
                nearby_sensors.append(other_sensor)

        return nearby_sensors

    def add(self) -> Ack:
        raise NotImplementedError

    def delete(self) -> Ack:
        raise NotImplementedError

    def get(self, value: str) -> Buffer | None:
        return self.get_buffer(value)
