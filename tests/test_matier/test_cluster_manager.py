import queue
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from guardian_layer.managers.buffer_manger import BufferManager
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


@pytest.fixture
def manager():
    return ClusterManager()


@pytest.fixture
def sensor():
    return Sensor(
        sensor_id="sensor-1",
        cluster_id="temperature",
        value=25.0,
        unit="C",
        timestamp=datetime.now(UTC),
        metadata=Metadata(
            lat=36.8,
            lon=10.18,
            packet_order=1,
            type="temperature",
            lower_range=-20,
            upper_range=60,
        ),
    )


def test_initialization(manager):
    assert manager.clusters == {}
    assert len(manager) == 0
    assert isinstance(manager.flush_queue, queue.Queue)


def test_custom_queue():
    flush_queue = queue.Queue()
    manager = ClusterManager(flush_queue)

    assert manager.flush_queue is flush_queue


def test_validate_missing_cluster(manager):
    ack = manager.validate("unknown")

    assert isinstance(ack, Ack)
    assert not ack.ok
    assert ack.status == Status.FAILED
    assert ack.sender == Component.CLUSTER
    assert ack.receiver == Component.CONSUMER
    assert ack.detail == "Cluster unknown not found"


def test_validate_existing_cluster(manager, sensor):
    manager.create(sensor)

    ack = manager.validate(sensor.cluster_id)

    assert ack.ok
    assert ack.status == Status.SUCCESS
    assert ack.detail == "Cluster temperature exists"


def test_create_cluster(manager, sensor):
    cluster = manager.create(sensor)

    assert isinstance(cluster, Cluster)
    assert cluster.id == sensor.cluster_id
    assert cluster.sensor_type == "temperature"
    assert sensor.sensor_id in cluster.buffers
    assert isinstance(cluster.buffers[sensor.sensor_id], BufferManager)
    assert len(manager) == 1


def test_create_duplicate_cluster(manager, sensor):
    first = manager.create(sensor)
    second = manager.create(sensor)

    assert second is None
    assert manager.clusters[sensor.cluster_id] is first
    assert len(manager) == 1


def test_create_uses_shared_queue(manager, sensor):
    cluster = manager.create(sensor)

    buffer_manager = cluster.buffers[sensor.sensor_id]

    assert buffer_manager.flush_queue is manager.flush_queue


def test_add_missing_cluster(manager, sensor):
    ack = manager.add(sensor)

    assert not ack.ok
    assert ack.status == Status.FAILED
    assert ack.sender == Component.CLUSTER
    assert ack.receiver == Component.CONSUMER
    assert len(manager) == 0


def test_add_sensor_to_cluster(manager, sensor):
    manager.create(sensor)

    ack = manager.add(sensor)

    assert ack.ok
    assert ack.status == Status.SUCCESS
    assert ack.sender == Component.CLUSTER
    assert ack.receiver == Component.CONSUMER

    cluster = manager.clusters[sensor.cluster_id]
    buffer_manager = cluster.buffers[sensor.sensor_id]

    buffer = buffer_manager.get(sensor.sensor_id)

    assert isinstance(buffer, Buffer)
    assert buffer.readings == [sensor]
    assert cluster.last_update == buffer.last_update


def test_add_creates_new_sensor_manager(manager, sensor):
    manager.create(sensor)

    second_sensor = sensor.model_copy(update={"sensor_id": "sensor-2"})

    ack = manager.add(second_sensor)

    cluster = manager.clusters[sensor.cluster_id]

    assert ack.ok
    assert len(cluster.buffers) == 2
    assert "sensor-1" in cluster.buffers
    assert "sensor-2" in cluster.buffers
    assert cluster.buffers["sensor-2"].flush_queue is manager.flush_queue


def test_add_existing_sensor(manager, sensor):
    manager.create(sensor)
    manager.add(sensor)

    cluster = manager.clusters[sensor.cluster_id]
    buffer_manager = cluster.buffers[sensor.sensor_id]

    with patch.object(
        buffer_manager,
        "add",
        return_value=Ack(
            id="ack-1",
            detail="Sensor added",
            status=Status.SUCCESS,
            sender=Component.BUFFER,
            receiver=Component.CLUSTER,
        ),
    ) as mock_add:
        ack = manager.add(sensor)

    assert ack.ok
    assert ack.detail == "Sensor added"
    mock_add.assert_called_once_with(sensor)
    assert len(cluster.buffers) == 1


def test_add_propagates_buffer_failure(manager, sensor):
    manager.create(sensor)

    cluster = manager.clusters[sensor.cluster_id]
    buffer_manager = cluster.buffers[sensor.sensor_id]

    failed_ack = Ack(
        id="failed-1",
        detail="Buffer failure",
        status=Status.FAILED,
        sender=Component.BUFFER,
        receiver=Component.CLUSTER,
    )

    with patch.object(
        buffer_manager,
        "add",
        return_value=failed_ack,
    ):
        ack = manager.add(sensor)

    assert not ack.ok
    assert ack.status == Status.FAILED
    assert ack.detail == "Buffer failure"
    assert ack.sender == Component.CLUSTER
    assert ack.receiver == Component.CONSUMER


def test_get_existing_cluster(manager, sensor):
    created = manager.create(sensor)

    result = manager.get(sensor.cluster_id)

    assert result is created
    assert isinstance(result, Cluster)


def test_get_missing_cluster(manager):
    result = manager.get("unknown")

    assert isinstance(result, Ack)
    assert result.status == Status.FAILED


def test_delete_existing_cluster(manager, sensor):
    manager.create(sensor)

    ack = manager.delete(sensor.cluster_id)

    assert ack.ok
    assert ack.status == Status.SUCCESS
    assert sensor.cluster_id not in manager.clusters
    assert len(manager) == 0


def test_delete_missing_cluster(manager):
    ack = manager.delete("unknown")

    assert not ack.ok
    assert ack.status == Status.FAILED


def test_len(manager, sensor):
    assert len(manager) == 0

    manager.create(sensor)
    assert len(manager) == 1

    second_sensor = sensor.model_copy(
        update={
            "sensor_id": "sensor-2",
            "cluster_id": "humidity",
        }
    )

    manager.create(second_sensor)
    assert len(manager) == 2

    manager.delete("temperature")
    assert len(manager) == 1
