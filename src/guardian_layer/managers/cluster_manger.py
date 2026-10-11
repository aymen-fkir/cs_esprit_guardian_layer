from uuid import uuid4

from guardian_layer.managers.buffer_manger import BufferManager
from guardian_layer.managers.interface.manager_interface import ManagerInterface
from guardian_layer.utils.schema import Ack, Buffer, Cluster, Component, Sensor, Status


class ClusterManager(ManagerInterface):
    """Manage clusters and the buffers belonging to each sensor."""

    def __init__(self) -> None:
        self.clusters: dict[str, Cluster] = {}

    def validate(self, value: str) -> Ack:
        """Check whether a cluster exists."""

        if value not in self.clusters:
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
        """Create a cluster buffer for a sensor."""

        cluster = self._get_or_create_cluster(sensor)
        buffer_manager = cluster.buffers.get(sensor.sensor_id)
        if buffer_manager is None:
            buffer_manager = BufferManager(cluster_id=cluster.id)
            cluster.buffers[sensor.sensor_id] = buffer_manager

        buffer = buffer_manager.create(sensor)
        if buffer is not None:
            cluster.last_update = buffer.last_update
        return buffer

    def add(self, sensor: Sensor) -> Ack:
        """Add a sensor reading to its cluster buffer."""

        cluster = self._get_or_create_cluster(sensor)
        buffer_manager = cluster.buffers.get(sensor.sensor_id)
        if buffer_manager is None:
            buffer_manager = BufferManager(cluster_id=cluster.id)
            cluster.buffers[sensor.sensor_id] = buffer_manager

        buffer_ack = buffer_manager.add(sensor)
        if buffer_ack.ok:
            buffer = buffer_manager.get(sensor.sensor_id)
            if isinstance(buffer, Buffer):
                cluster.last_update = buffer.last_update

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

        del self.clusters[id]
        return Ack(
            id=str(uuid4()),
            detail=f"Cluster {id} deleted successfully",
            status=Status.SUCCESS,
            sender=Component.CLUSTER,
            receiver=Component.CONSUMER,
        )

    def get(self, value: str) -> Cluster | Ack:
        """Return a cluster by its ID."""

        validation = self.validate(value)
        if not validation.ok:
            return validation
        return self.clusters[value]

    def _get_or_create_cluster(self, sensor: Sensor) -> Cluster:
        cluster = self.clusters.get(sensor.cluster_id)
        if cluster is None:
            sensor_type = (
                sensor.metadata.type
                if sensor.metadata is not None
                else sensor.cluster_id
            )
            cluster = Cluster(id=sensor.cluster_id, sensor_type=sensor_type)
            self.clusters[sensor.cluster_id] = cluster
        return cluster

    def __len__(self) -> int:
        """Return the number of clusters."""

        return len(self.clusters)
