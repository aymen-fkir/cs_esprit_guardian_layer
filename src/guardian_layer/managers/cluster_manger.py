from guardian_layer.managers.buffer_manger import BufferManager
from guardian_layer.managers.interface.manager_interface import ManagerInterface
from guardian_layer.utils.schema import Ack, Cluster, Sensor


class ClusterManager(ManagerInterface):
    """Singleton manager responsible for all sensor clusters."""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def __init__(self) -> None:
        if getattr(self, "_initialized", False):
            return

        # cluster_id -> BufferManager
        self._clusters: dict[str, BufferManager] = {}

        self._initialized = True

    def add_sensor(self, sensor: Sensor) -> None:
        """Route a sensor reading to its corresponding cluster."""

        cluster = self._clusters.get(sensor.cluster_id)

        if cluster is None:
            cluster = BufferManager(
                cluster_id=sensor.cluster_id,
            )

            self._clusters[sensor.cluster_id] = cluster

        cluster.add_sensor(sensor)

    def flush_ready_buffers(self) -> None:
        """Process ready buffers across all clusters."""

        for cluster in self._clusters.values():
            cluster.flush_ready_buffers()

    def get(self, value: str) -> Cluster | None:
        """Return the cluster dataclass corresponding to its ID."""

        manager = self._clusters.get(value)

        if manager is None:
            return None

        return manager.get_cluster()

    def get_clusters(self) -> list[Cluster]:
        """Return all cluster dataclasses."""

        return [manager.get_cluster() for manager in self._clusters.values()]

    def __len__(self) -> int:
        """Return the number of clusters."""
        return len(self._clusters)

    def add(self) -> Ack:
        raise NotImplementedError("Define the add() arguments and Ack schema.")

    def delete(self) -> Ack:
        raise NotImplementedError("Define the delete() arguments and Ack schema.")
