from datetime import UTC, datetime
from uuid import uuid4

from guardian_layer.managers.interface.manager_interface import ManagerInterface
from guardian_layer.utils.schema import Ack, Buffer, Component, Sensor, Status


class BufferManager(ManagerInterface):
    """Manage sensor reading buffers for one cluster."""

    def __init__(self, cluster_id: str) -> None:
        self.cluster_id = cluster_id
        self.buffers: dict[str, Buffer] = {}

    def validate(self, value: str) -> Ack:
        """Check whether a sensor buffer exists."""

        if value not in self.buffers:
            return Ack(
                id=str(uuid4()),
                detail=f"Buffer {value} not found",
                status=Status.FAILED,
                sender=Component.BUFFER,
                receiver=Component.CLUSTER,
            )

        return Ack(
            id=str(uuid4()),
            detail=f"Buffer {value} exists",
            status=Status.SUCCESS,
            sender=Component.BUFFER,
            receiver=Component.CLUSTER,
        )

    def create(self, sensor: Sensor) -> Buffer | None:
        """Create a buffer for a sensor if it does not already exist."""

        if sensor.cluster_id != self.cluster_id:
            return None

        if self.validate(sensor.sensor_id).ok:
            return None

        now = datetime.now(UTC)
        buffer = Buffer(
            id=sensor.sensor_id,
            sensor_id=sensor.sensor_id,
            readings=(sensor,),
            last_update=now,
        )
        self.buffers[sensor.sensor_id] = buffer
        return buffer

    def add(self, sensor: Sensor) -> Ack:
        """Add a sensor reading to its buffer."""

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

        validation = self.validate(sensor.sensor_id)
        if not validation.ok:
            if self.create(sensor) is None:
                return Ack(
                    id=str(uuid4()),
                    detail=f"Failed to create buffer for sensor {sensor.sensor_id}",
                    status=Status.FAILED,
                    sender=Component.BUFFER,
                    receiver=Component.CLUSTER,
                )
        else:
            buffer = self.buffers[sensor.sensor_id]
            buffer.readings = (*buffer.readings, sensor)
            buffer.last_update = datetime.now(UTC)

        return Ack(
            id=str(uuid4()),
            detail=f"Sensor {sensor.sensor_id} added successfully",
            status=Status.SUCCESS,
            sender=Component.BUFFER,
            receiver=Component.CLUSTER,
        )

    def delete(self, id: str) -> Ack:
        """Delete one sensor buffer."""

        validation = self.validate(id)
        if not validation.ok:
            return validation

        del self.buffers[id]
        return Ack(
            id=str(uuid4()),
            detail=f"Buffer {id} deleted successfully",
            status=Status.SUCCESS,
            sender=Component.BUFFER,
            receiver=Component.CLUSTER,
        )

    def get(self, value: str) -> Buffer | Ack:
        """Return a sensor buffer or an acknowledgment if it does not exist."""

        validation = self.validate(value)
        if not validation.ok:
            return validation
        return self.buffers[value]
