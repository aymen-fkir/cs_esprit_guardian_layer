from concurrent.futures import ThreadPoolExecutor

from .buffer_manegment import BufferManager
from .sensor import Sensor


class ClusterManager:
    """Manage all sensor-type clusters."""

    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super().__new__(cls)

        return cls._instance

    def __init__(self, max_workers: int = 4) -> None:
        # Prevent initialization more than once
        if hasattr(self, "_initialized"):
            return

        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="sensor-worker",
        )

        # cluster_id -> BufferManager
        self._clusters: dict[str, BufferManager] = {}

        self._initialized = True

    def add_sensor(self, sensor: Sensor) -> None:
        """Route a sensor reading to its cluster."""

        cluster = self._clusters.get(sensor.cluster_id)

        if cluster is None:
            cluster = BufferManager(
                cluster_id=sensor.cluster_id,
                executor=self._executor,
            )

            self._clusters[sensor.cluster_id] = cluster

        cluster.add_sensor(sensor)

    def flush_ready_buffers(self) -> None:
        """Flush all buffers that are ready."""

        for cluster in self._clusters.values():
            cluster.flush_ready_buffers()

    def shutdown(self) -> None:
        """Shutdown the shared worker pool."""

        self._executor.shutdown(wait=True)
