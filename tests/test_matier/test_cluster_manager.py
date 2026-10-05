from datetime import datetime
from unittest.mock import MagicMock, patch

from guardian_layer.matier.ClusterManager import ClusterManager
from guardian_layer.matier.sensor import Metadata, Sensor


def make_sensor(sensor_id: str, cluster_id: str) -> Sensor:
    return Sensor(
        sensor_id=sensor_id,
        cluster_id=cluster_id,
        value=20.0,
        unit="C",
        timestamp=datetime(2026, 10, 3, 12, 0, 0),
        metadata=Metadata(packet_order=1, type=cluster_id),
    )


def test_constructor_creates_shared_thread_pool() -> None:
    with patch("guardian_layer.matier.ClusterManager.ThreadPoolExecutor") as pool_cls:
        executor = pool_cls.return_value
        manager = ClusterManager(max_workers=8)

    pool_cls.assert_called_once_with(
        max_workers=8,
        thread_name_prefix="sensor-worker",
    )
    assert manager._executor is executor


def test_add_sensor_creates_cluster_and_routes_sensor() -> None:
    sensor = make_sensor("sensor-1", "temperature")

    with patch("guardian_layer.matier.ClusterManager.BufferManager") as manager_cls:
        cluster_manager = ClusterManager()
        cluster = manager_cls.return_value

        cluster_manager.add_sensor(sensor)

    manager_cls.assert_called_once_with(
        cluster_id="temperature",
        executor=cluster_manager._executor,
    )
    cluster.add_sensor.assert_called_once_with(sensor)
    cluster_manager.shutdown()


def test_add_sensor_reuses_existing_cluster() -> None:
    cluster_manager = ClusterManager()
    existing_cluster = MagicMock()
    cluster_manager._clusters["temperature"] = existing_cluster
    first = make_sensor("sensor-1", "temperature")
    second = make_sensor("sensor-2", "temperature")

    cluster_manager.add_sensor(first)
    cluster_manager.add_sensor(second)

    assert existing_cluster.add_sensor.call_count == 2
    assert len(cluster_manager._clusters) == 1
    cluster_manager.shutdown()


def test_different_cluster_ids_create_different_clusters() -> None:
    with patch("guardian_layer.matier.ClusterManager.BufferManager") as manager_cls:
        cluster_manager = ClusterManager()
        manager_cls.side_effect = [MagicMock(), MagicMock()]

        cluster_manager.add_sensor(make_sensor("sensor-1", "temperature"))
        cluster_manager.add_sensor(make_sensor("sensor-2", "humidity"))

        assert len(cluster_manager._clusters) == 2
        assert manager_cls.call_count == 2
        cluster_manager.shutdown()


def test_flush_ready_buffers_calls_every_cluster() -> None:
    cluster_manager = ClusterManager()
    cluster_1 = MagicMock()
    cluster_2 = MagicMock()
    cluster_manager._clusters = {
        "temperature": cluster_1,
        "humidity": cluster_2,
    }

    cluster_manager.flush_ready_buffers()

    cluster_1.flush_ready_buffers.assert_called_once_with()
    cluster_2.flush_ready_buffers.assert_called_once_with()
    cluster_manager.shutdown()


def test_shutdown_closes_executor() -> None:
    with patch("guardian_layer.matier.ClusterManager.ThreadPoolExecutor") as pool_cls:
        executor = pool_cls.return_value
        cluster_manager = ClusterManager()

        cluster_manager.shutdown()

    executor.shutdown.assert_called_once_with(wait=True)
