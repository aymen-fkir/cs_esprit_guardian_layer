import time
from datetime import UTC, datetime
from math import asin, cos, radians, sin, sqrt
from typing import cast
from uuid import uuid4

from guardian_layer.managers.interface.manager_interface import ManagerInterface
from guardian_layer.utils.schema import (
    Ack,
    Buffer,
    Cluster,
    Component,
    Sensor,
    Status,
)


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

        # Timing information keyed by sensor_id
        self._arrival_times: dict[str, list[float]] = {}
        self._next_flush_at: dict[str, float] = {}

    def validate(self, value: str) -> Ack:
        """Validate whether a sensor buffer exists."""

        if value not in self.cluster.buffers:
            return Ack(
                id=str(uuid4()),
                detail=f"Buffer {value} not found",
                status=Status.FAILED,
                sender=Component.BUFFER,
                receiver=Component.CLUSTER,
            )

        return Ack(
            id=str(uuid4()),
            detail=f"Buffer {value} validated successfully",
            status=Status.SUCCESS,
            sender=Component.BUFFER,
            receiver=Component.CLUSTER,
        )

    def create(self, sensor: Sensor) -> Buffer | None:
        """Create a new buffer without modifying existing buffers."""

        if sensor.cluster_id != self.cluster_id:
            return None

        sensor_id = sensor.sensor_id

        if self.validate(sensor_id).ok:
            return None

        now = datetime.now(UTC)
        arrival_time = time.monotonic()

        buffer = Buffer(
            id=sensor_id,
            sensor_id=sensor_id,
            readings=(sensor,),
            last_update=now,
        )

        buffers = cast(dict[str, Buffer], self.cluster.buffers)

        buffers[sensor_id] = buffer

        self._arrival_times[sensor_id] = [arrival_time]

        self._next_flush_at[sensor_id] = arrival_time + self.WINDOW_SECONDS

        self.cluster.last_update = now

        return buffer

    def add(self, sensor: Sensor) -> Ack:
        """Add a sensor reading to its corresponding buffer."""

        if sensor.cluster_id != self.cluster_id:
            return Ack(
                id=str(uuid4()),
                detail=(
                    f"Sensor {sensor.sensor_id} belongs to cluster "
                    f"{sensor.cluster_id}, not {self.cluster_id}"
                ),
                status=Status.FAILED,
                sender=Component.BUFFER,
                receiver=Component.CLUSTER,
            )

        sensor_id = sensor.sensor_id

        validation = self.validate(sensor_id)

        if not validation.ok:
            buffer = self.create(sensor)

            if buffer is None:
                return Ack(
                    id=str(uuid4()),
                    detail=f"Failed to create buffer for sensor {sensor_id}",
                    status=Status.FAILED,
                    sender=Component.BUFFER,
                    receiver=Component.CLUSTER,
                )

        else:
            buffer = self.get_buffer(sensor_id)

            if isinstance(buffer, Ack):
                return buffer

            now = datetime.now(UTC)
            arrival_time = time.monotonic()

            buffer.readings = (*buffer.readings, sensor)
            buffer.last_update = now

            self._arrival_times[sensor_id].append(arrival_time)

            self.cluster.last_update = now

        return Ack(
            id=str(uuid4()),
            detail=f"Sensor {sensor_id} added successfully",
            status=Status.SUCCESS,
            sender=Component.BUFFER,
            receiver=Component.CLUSTER,
        )

    def delete(self, id: str) -> Ack:
        """Delete a sensor buffer and its timing information."""

        validation = self.validate(id)

        if not validation.ok:
            return validation

        del self.cluster.buffers[id]

        self._arrival_times.pop(id, None)
        self._next_flush_at.pop(id, None)

        self.cluster.last_update = datetime.now(UTC)

        return Ack(
            id=str(uuid4()),
            detail=f"Sensor {id} deleted successfully",
            status=Status.SUCCESS,
            sender=Component.BUFFER,
            receiver=Component.CLUSTER,
        )

    def get(self, value: str) -> Buffer | Ack:
        """Return a sensor buffer or a failed acknowledgment."""

        validation = self.validate(value)

        if not validation.ok:
            return validation

        buffers = cast(dict[str, Buffer], self.cluster.buffers)

        return buffers[value]

    def get_buffer(self, sensor_id: str) -> Buffer | Ack:
        """Return the buffer belonging to a sensor."""

        return self.get(sensor_id)

    def get_buffers(self) -> list[Buffer]:
        """Return all buffers in the cluster."""

        buffers = cast(dict[str, Buffer], self.cluster.buffers)

        return list(buffers.values())

    def get_cluster(self) -> Cluster:
        """Return the cluster dataclass."""

        return self.cluster

    def flush_ready_buffers(self) -> None:
        """Process ready windows and retain the latest 10 seconds."""

        now = time.monotonic()

        buffers = cast(dict[str, Buffer], self.cluster.buffers)

        for sensor_id, buffer in list(buffers.items()):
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

            self._process_window(sensor_id, window)

    def _process_window(
        self,
        sensor_id: str,
        window: Buffer,
    ) -> None:
        """Process sensor readings synchronously."""

        sorted_window = sorted(
            window.readings,
            key=lambda sensor: sensor.timestamp,
        )

        print(f"Processing sensor {sensor_id}: {len(sorted_window)} readings")

    def __len__(self) -> int:
        """Return the number of buffers."""

        return self.cluster.length

    def distance_between_sensors(
        self,
        sensor1: Sensor,
        sensor2: Sensor,
    ) -> float | None:
        """Calculate distance between two sensors in meters."""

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

        c = 2 * asin(sqrt(min(1.0, a)))

        return 6_371_000 * c

    def get_nearby_sensors(
        self,
        sensor: Sensor,
        radius_meters: float = 200,
    ) -> list[Sensor]:
        """Return nearby sensors within the specified radius."""

        nearby_sensors: list[Sensor] = []

        buffers = cast(dict[str, Buffer], self.cluster.buffers)

        latest_readings = [
            buffer.readings[-1]
            for buffer in buffers.values()
            if (buffer.sensor_id != sensor.sensor_id and buffer.readings)
        ]

        for other_sensor in latest_readings:
            distance = self.distance_between_sensors(
                sensor,
                other_sensor,
            )

            if distance is not None and distance <= radius_meters:
                nearby_sensors.append(other_sensor)

        return nearby_sensors
