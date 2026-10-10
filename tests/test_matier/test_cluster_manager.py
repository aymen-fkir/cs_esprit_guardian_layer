from datetime import datetime
from typing import cast
from unittest.mock import MagicMock, patch

from guardian_layer.managers.cluster_manger import ClusterManager
from guardian_layer.utils.schema import (
    Ack,
    Buffer,
    Cluster,
    Component,
    Metadata,
    Sensor,
    Status,
)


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


def make_ack(
    status: Status = Status.SUCCESS,
    detail: str = "Sensor added successfully",
) -> Ack:
    return Ack(
        id="ack-1",
        detail=detail,
        status=status,
        sender=Component.BUFFER,
        receiver=Component.CLUSTER,
    )


def test_different_instances() -> None:
    assert ClusterManager() is not ClusterManager()


def test_init_empty_clusters() -> None:
    manager = ClusterManager()
    assert manager._clusters == {}
    assert manager._buffer_managers == {}


def test_validate_existing_cluster() -> None:
    manager = ClusterManager()
    manager._clusters["temperature"] = Cluster(
        id="temperature", sensor_type="temperature"
    )
    result = manager.validate("temperature")
    assert isinstance(result, Ack)
    assert result.status == Status.SUCCESS
    assert result.ok is True
    assert result.sender == Component.CLUSTER
    assert result.receiver == Component.CONSUMER


def test_validate_nonexistent_cluster() -> None:
    manager = ClusterManager()
    result = manager.validate("unknown")
    assert isinstance(result, Ack)
    assert result.status == Status.FAILED
    assert result.ok is False
    assert result.detail == "Cluster unknown not found"


@patch("guardian_layer.managers.cluster_manger.BufferManager")
def test_create_creates_cluster_and_buffer(manager_cls: MagicMock) -> None:
    manager = ClusterManager()
    sensor = make_sensor()
    fake_manager = manager_cls.return_value
    cluster = Cluster(id="temperature", sensor_type="temperature")
    buffer = Buffer(
        id=sensor.sensor_id,
        sensor_id=sensor.sensor_id,
        readings=(sensor,),
        last_update=datetime.now(),
    )
    fake_manager.get_cluster.return_value = cluster
    fake_manager.create.return_value = buffer

    result = manager.create(sensor)

    assert result is buffer
    manager_cls.assert_called_once_with(cluster_id="temperature")
    assert manager._clusters["temperature"] is cluster
    assert manager._buffer_managers["temperature"] is fake_manager
    cast(MagicMock, fake_manager.create).assert_called_once_with(sensor)


@patch("guardian_layer.managers.cluster_manger.BufferManager")
def test_create_reuses_cluster(manager_cls: MagicMock) -> None:
    manager = ClusterManager()
    fake_manager = manager_cls.return_value
    fake_manager.get_cluster.return_value = Cluster(
        id="temperature", sensor_type="temperature"
    )
    fake_manager.create.return_value = None
    sensor_1 = make_sensor(sensor_id="sensor-1")
    sensor_2 = make_sensor(sensor_id="sensor-2")

    assert manager.create(sensor_1) is None
    assert manager.create(sensor_2) is None

    manager_cls.assert_called_once_with(cluster_id="temperature")
    mock_create = cast(MagicMock, fake_manager.create)
    assert mock_create.call_count == 2
    mock_create.assert_any_call(sensor_1)
    mock_create.assert_any_call(sensor_2)


@patch("guardian_layer.managers.cluster_manger.BufferManager")
def test_add_creates_cluster(manager_cls: MagicMock) -> None:
    manager = ClusterManager()
    sensor = make_sensor()
    fake_manager = manager_cls.return_value
    cluster = Cluster(id="temperature", sensor_type="temperature")
    fake_manager.get_cluster.return_value = cluster
    fake_manager.add.return_value = make_ack()

    result = manager.add(sensor)

    manager_cls.assert_called_once_with(cluster_id="temperature")
    assert manager._clusters["temperature"] is cluster
    assert manager._buffer_managers["temperature"] is fake_manager
    cast(MagicMock, fake_manager.add).assert_called_once_with(sensor)
    assert isinstance(result, Ack)
    assert result.status == Status.SUCCESS
    assert result.sender == Component.CLUSTER
    assert result.receiver == Component.CONSUMER


@patch("guardian_layer.managers.cluster_manger.BufferManager")
def test_add_reuses_existing_cluster(manager_cls: MagicMock) -> None:
    manager = ClusterManager()
    fake_manager = manager_cls.return_value
    fake_manager.get_cluster.return_value = Cluster(
        id="temperature", sensor_type="temperature"
    )
    fake_manager.add.return_value = make_ack()
    sensor_1 = make_sensor(sensor_id="sensor-1")
    sensor_2 = make_sensor(sensor_id="sensor-2")

    manager.add(sensor_1)
    manager.add(sensor_2)

    manager_cls.assert_called_once_with(cluster_id="temperature")
    assert len(manager._clusters) == 1
    mock_add = cast(MagicMock, fake_manager.add)
    assert mock_add.call_count == 2
    mock_add.assert_any_call(sensor_1)
    mock_add.assert_any_call(sensor_2)


@patch("guardian_layer.managers.cluster_manger.BufferManager")
def test_different_cluster_ids_create_different_clusters(
    manager_cls: MagicMock,
) -> None:
    manager = ClusterManager()
    temperature_manager = MagicMock()
    humidity_manager = MagicMock()
    temperature_cluster = Cluster(id="temperature", sensor_type="temperature")
    humidity_cluster = Cluster(id="humidity", sensor_type="humidity")
    temperature_manager.get_cluster.return_value = temperature_cluster
    humidity_manager.get_cluster.return_value = humidity_cluster
    temperature_manager.add.return_value = make_ack()
    humidity_manager.add.return_value = make_ack()
    manager_cls.side_effect = [temperature_manager, humidity_manager]
    temperature_sensor = make_sensor(cluster_id="temperature")
    humidity_sensor = make_sensor(sensor_id="sensor-2", cluster_id="humidity")

    manager.add(temperature_sensor)
    manager.add(humidity_sensor)

    assert len(manager._clusters) == 2
    assert manager._clusters["temperature"] is temperature_cluster
    assert manager._clusters["humidity"] is humidity_cluster
    assert manager_cls.call_count == 2
    cast(MagicMock, temperature_manager.add).assert_called_once_with(temperature_sensor)
    cast(MagicMock, humidity_manager.add).assert_called_once_with(humidity_sensor)


@patch("guardian_layer.managers.cluster_manger.BufferManager")
def test_add_propagates_failed_ack(manager_cls: MagicMock) -> None:
    manager = ClusterManager()
    fake_manager = manager_cls.return_value
    fake_manager.get_cluster.return_value = Cluster(
        id="temperature", sensor_type="temperature"
    )
    fake_manager.add.return_value = make_ack(
        status=Status.FAILED, detail="Sensor rejected"
    )

    result = manager.add(make_sensor())

    assert result.status == Status.FAILED
    assert result.ok is False
    assert result.detail == "Sensor rejected"
    assert result.sender == Component.CLUSTER
    assert result.receiver == Component.CONSUMER


def test_add_with_real_buffer_manager() -> None:
    manager = ClusterManager()
    sensor = make_sensor()

    result = manager.add(sensor)
    cluster = manager.get("temperature")

    assert result.status == Status.SUCCESS
    assert result.ok is True
    assert isinstance(cluster, Cluster)
    # Cluster.buffers is annotated with BufferManager in the supplied schema,
    # but BufferManager stores Buffer instances there at runtime.
    actual_buffer = cast(Buffer, cluster.buffers["sensor-1"])
    assert actual_buffer.readings == (sensor,)


def test_get_existing_cluster() -> None:
    manager = ClusterManager()
    cluster = Cluster(id="temperature", sensor_type="temperature")
    manager._clusters["temperature"] = cluster
    assert manager.get("temperature") is cluster


def test_get_nonexistent_cluster_returns_failed_ack() -> None:
    manager = ClusterManager()
    result = manager.get("unknown")
    assert isinstance(result, Ack)
    assert result.status == Status.FAILED
    assert result.ok is False
    assert result.detail == "Cluster unknown not found"


def test_len_returns_number_of_clusters() -> None:
    manager = ClusterManager()
    manager._clusters = {
        "temperature": Cluster(id="temperature", sensor_type="temperature"),
        "humidity": Cluster(id="humidity", sensor_type="humidity"),
    }
    assert len(manager) == 2


def test_len_when_empty() -> None:
    assert len(ClusterManager()) == 0


def test_delete_existing_cluster() -> None:
    manager = ClusterManager()
    manager.add(make_sensor())

    result = manager.delete("temperature")

    assert isinstance(result, Ack)
    assert result.status == Status.SUCCESS
    assert result.ok is True
    assert result.sender == Component.CLUSTER
    assert result.receiver == Component.CONSUMER
    assert "temperature" not in manager._clusters
    assert "temperature" not in manager._buffer_managers
    assert len(manager) == 0


def test_delete_nonexistent_cluster() -> None:
    manager = ClusterManager()
    result = manager.delete("unknown")
    assert isinstance(result, Ack)
    assert result.status == Status.FAILED
    assert result.ok is False
    assert result.detail == "Cluster unknown not found"
    assert len(manager) == 0


def test_delete_only_target_cluster() -> None:
    manager = ClusterManager()
    manager.add(make_sensor(sensor_id="sensor-1", cluster_id="temperature"))
    manager.add(make_sensor(sensor_id="sensor-2", cluster_id="humidity"))

    result = manager.delete("temperature")

    assert result.status == Status.SUCCESS
    assert "temperature" not in manager._clusters
    assert "temperature" not in manager._buffer_managers
    assert "humidity" in manager._clusters
    assert "humidity" in manager._buffer_managers
    assert len(manager) == 1
