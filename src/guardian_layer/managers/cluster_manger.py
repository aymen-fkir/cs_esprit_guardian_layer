from uuid import uuid4

from guardian_layer.managers.buffer_manger import BufferManager
from guardian_layer.managers.interface.manager_interface import ManagerInterface
from guardian_layer.utils.schema import (
    Ack,
    Buffer,
    Cluster,
    Component,
    Sensor,
    Status,
)


class ClusterManager(ManagerInterface):
    """Manager responsible for all sensor clusters."""

    def __init__(self) -> None:
        # cluster_id -> Cluster
        self._clusters: dict[str, Cluster] = {}

        # cluster_id -> BufferManager
        self._buffer_managers: dict[str, BufferManager] = {}

    def validate(self, value: str) -> Ack:
        """Check whether a cluster exists."""

        if value not in self._clusters:
            return Ack(
                id=str(uuid4()),
                detail=f"Cluster {value} not found",
                status=Status.FAILED,
                sender=Component.CLUSTER,
                receiver=Component.CONSUMER,
            )

        return Ack(
            id=str(uuid4()),
            detail=f"Cluster {value} exists",
            status=Status.SUCCESS,
            sender=Component.CLUSTER,
            receiver=Component.CONSUMER,
        )

    def create(self, sensor: Sensor) -> Buffer | None:
        """Create a new sensor buffer in its corresponding cluster."""

        cluster_id = sensor.cluster_id

        if cluster_id not in self._clusters:
            manager = BufferManager(cluster_id=cluster_id)

            self._buffer_managers[cluster_id] = manager
            self._clusters[cluster_id] = manager.get_cluster()

        manager = self._buffer_managers[cluster_id]

        return manager.create(sensor)

    def add(self, sensor: Sensor) -> Ack:
        """Add a sensor reading to its corresponding cluster."""

        cluster_id = sensor.cluster_id

        if not self.validate(cluster_id).ok:
            manager = BufferManager(cluster_id=cluster_id)

            self._buffer_managers[cluster_id] = manager
            self._clusters[cluster_id] = manager.get_cluster()

        manager = self._buffer_managers[cluster_id]

        buffer_ack = manager.add(sensor)

        return Ack(
            id=str(uuid4()),
            detail=buffer_ack.detail,
            status=buffer_ack.status,
            sender=Component.CLUSTER,
            receiver=Component.CONSUMER,
        )

    def delete(self, id: str) -> Ack:
        """Delete a cluster and all its buffers."""

        validation = self.validate(id)

        if not validation.ok:
            return validation

        del self._clusters[id]
        self._buffer_managers.pop(id, None)

        return Ack(
            id=str(uuid4()),
            detail=f"Cluster {id} deleted successfully",
            status=Status.SUCCESS,
            sender=Component.CLUSTER,
            receiver=Component.CONSUMER,
        )

    def get(self, value: str) -> Cluster | Ack:
        """Return a cluster by its ID."""

        if not self.validate(value).ok:
            return self.validate(value)

        return self._clusters[value]

    def __len__(self) -> int:
        """Return the number of clusters."""

        return len(self._clusters)
