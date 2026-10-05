from collections.abc import Generator
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from guardian_layer.matier.ClusterManager import ClusterManager
from guardian_layer.matier.sensor import Metadata, Sensor


@pytest.fixture(autouse=True)
def reset_singleton() -> Generator[None, None, None]:
    ClusterManager._instance = None

    yield

    ClusterManager._instance = None


def make_sensor(
    sensor_id: str = "sensor-1",
    cluster_id: str = "temperature",
) -> Sensor:
    return Sensor(
        sensor_id=sensor_id,
        cluster_id=cluster_id,
        value=25.0,
        unit="C",
        timestamp=datetime.now(),
        metadata=Metadata(
            lat=36.8,
            lon=10.18,
            packet_order=1,
            type=cluster_id,
            lower_range=-20,
            upper_range=60,
        ),
    )


def test_singleton_returns_same_instance() -> None:
    manager_1 = ClusterManager()
    manager_2 = ClusterManager()

    assert manager_1 is manager_2


def test_singleton_does_not_reinitialize_clusters() -> None:
    manager_1 = ClusterManager()

    fake_cluster = MagicMock()
    manager_1._clusters["temperature"] = fake_cluster

    manager_2 = ClusterManager()

    assert manager_2._clusters["temperature"] is fake_cluster


@patch("guardian_layer.matier.ClusterManager.ThreadPoolExecutor")
def test_constructor_creates_shared_thread_pool(
    pool_cls: MagicMock,
) -> None:
    executor = MagicMock()
    pool_cls.return_value = executor

    manager = ClusterManager(max_workers=8)

    pool_cls.assert_called_once_with(
        max_workers=8,
        thread_name_prefix="sensor-worker",
    )

    assert manager._executor is executor


@patch("guardian_layer.matier.ClusterManager.BufferManager")
def test_add_sensor_creates_cluster(
    manager_cls: MagicMock,
) -> None:
    manager = ClusterManager()
    sensor = make_sensor()

    fake_cluster = MagicMock()
    manager_cls.return_value = fake_cluster

    manager.add_sensor(sensor)

    manager_cls.assert_called_once_with(
        cluster_id="temperature",
        executor=manager._executor,
    )

    assert manager._clusters["temperature"] is fake_cluster

    fake_cluster.add_sensor.assert_called_once_with(sensor)


@patch("guardian_layer.matier.ClusterManager.BufferManager")
def test_add_sensor_reuses_existing_cluster(
    manager_cls: MagicMock,
) -> None:
    manager = ClusterManager()

    fake_cluster = MagicMock()
    manager_cls.return_value = fake_cluster

    sensor_1 = make_sensor(
        sensor_id="sensor-1",
        cluster_id="temperature",
    )

    sensor_2 = make_sensor(
        sensor_id="sensor-2",
        cluster_id="temperature",
    )

    manager.add_sensor(sensor_1)
    manager.add_sensor(sensor_2)

    manager_cls.assert_called_once()

    assert fake_cluster.add_sensor.call_count == 2

    fake_cluster.add_sensor.assert_any_call(sensor_1)
    fake_cluster.add_sensor.assert_any_call(sensor_2)


@patch("guardian_layer.matier.ClusterManager.BufferManager")
def test_different_cluster_ids_create_different_clusters(
    manager_cls: MagicMock,
) -> None:
    manager = ClusterManager()

    temperature_cluster = MagicMock()
    humidity_cluster = MagicMock()

    manager_cls.side_effect = [
        temperature_cluster,
        humidity_cluster,
    ]

    temperature_sensor = make_sensor(
        sensor_id="sensor-1",
        cluster_id="temperature",
    )

    humidity_sensor = make_sensor(
        sensor_id="sensor-2",
        cluster_id="humidity",
    )

    manager.add_sensor(temperature_sensor)
    manager.add_sensor(humidity_sensor)

    assert len(manager._clusters) == 2

    assert "temperature" in manager._clusters
    assert "humidity" in manager._clusters

    assert manager._clusters["temperature"] is temperature_cluster
    assert manager._clusters["humidity"] is humidity_cluster

    assert manager_cls.call_count == 2

    temperature_cluster.add_sensor.assert_called_once_with(temperature_sensor)

    humidity_cluster.add_sensor.assert_called_once_with(humidity_sensor)


def test_flush_ready_buffers_calls_all_clusters() -> None:
    manager = ClusterManager()

    cluster_1 = MagicMock()
    cluster_2 = MagicMock()
    cluster_3 = MagicMock()

    manager._clusters = {
        "temperature": cluster_1,
        "humidity": cluster_2,
        "pressure": cluster_3,
    }

    manager.flush_ready_buffers()

    cluster_1.flush_ready_buffers.assert_called_once_with()
    cluster_2.flush_ready_buffers.assert_called_once_with()
    cluster_3.flush_ready_buffers.assert_called_once_with()


def test_flush_ready_buffers_with_no_clusters() -> None:
    manager = ClusterManager()

    manager._clusters = {}

    manager.flush_ready_buffers()


@patch("guardian_layer.matier.ClusterManager.ThreadPoolExecutor")
def test_shutdown_closes_executor(
    pool_cls: MagicMock,
) -> None:
    executor = MagicMock()
    pool_cls.return_value = executor

    manager = ClusterManager()

    manager.shutdown()

    executor.shutdown.assert_called_once_with(wait=True)
