from datetime import datetime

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


def make_sensor(
    sensor_id: str = "sensor-1",
    cluster_id: str = "temperature",
    sensor_type: str = "temperature",
    value: float = 25.0,
) -> Sensor:
    return Sensor(
        sensor_id=sensor_id,
        cluster_id=cluster_id,
        value=value,
        unit="C",
        timestamp=datetime.now(),
        metadata=Metadata(
            lat=36.8,
            lon=10.18,
            packet_order=1,
            type=sensor_type,
            lower_range=-20,
            upper_range=60,
        ),
    )


def test_instances_are_independent() -> None:
    assert ClusterManager() is not ClusterManager()


def test_init_empty_clusters() -> None:
    assert ClusterManager().clusters == {}


def test_validate_checks_cluster_existence() -> None:
    manager = ClusterManager()
    missing = manager.validate("temperature")
    manager.clusters["temperature"] = Cluster(
        id="temperature",
        sensor_type="temperature",
    )

    existing = manager.validate("temperature")

    assert missing.status is Status.FAILED
    assert existing.status is Status.SUCCESS
    assert existing.sender is Component.CLUSTER
    assert existing.receiver is Component.CONSUMER


def test_create_builds_cluster_and_initializes_buffer_manager() -> None:
    manager = ClusterManager()
    sensor = make_sensor(sensor_type="thermometer")

    cluster = manager.create(sensor)

    assert isinstance(cluster, Cluster)
    assert manager.clusters["temperature"] is cluster
    assert cluster.sensor_type == "thermometer"
    assert isinstance(cluster.buffers["sensor-1"], BufferManager)
    assert cluster.buffers["sensor-1"].buffers == {}
    assert cluster.last_update is None


def test_create_does_not_replace_existing_cluster() -> None:
    manager = ClusterManager()
    cluster = manager.create(make_sensor())

    duplicate = manager.create(make_sensor(value=35.0, sensor_id="sensor-2"))

    assert cluster is not None
    assert duplicate is None
    assert manager.clusters["temperature"] is cluster
    assert len(cluster.buffers) == 1


def test_add_adds_reading_to_initialized_cluster_buffer() -> None:
    manager = ClusterManager()
    sensor = make_sensor()

    missing_cluster_ack = manager.add(sensor)
    assert missing_cluster_ack.status is Status.FAILED
    assert missing_cluster_ack.sender is Component.CLUSTER
    assert missing_cluster_ack.receiver is Component.CONSUMER
    assert missing_cluster_ack.detail == "Cluster temperature not found"

    manager.create(sensor)
    result = manager.add(sensor)

    assert result.ok
    assert result.sender is Component.CLUSTER
    assert result.receiver is Component.CONSUMER
    cluster = manager.clusters["temperature"]
    assert isinstance(cluster.buffers["sensor-1"], BufferManager)
    assert cluster.buffers["sensor-1"].buffers["sensor-1"].readings == [sensor]


def test_add_appends_readings_to_sensor_buffer() -> None:
    manager = ClusterManager()
    first = make_sensor(value=20.0)
    second = make_sensor(value=30.0)

    manager.create(first)
    first_ack = manager.add(first)
    second_ack = manager.add(second)

    buffer_manager = manager.clusters["temperature"].buffers["sensor-1"]
    buffer = buffer_manager.get("sensor-1")
    assert first_ack.ok
    assert second_ack.ok
    assert isinstance(buffer, Buffer)
    assert buffer.readings == [first, second]


def test_add_creates_independent_clusters() -> None:
    manager = ClusterManager()

    temperature_sensor = make_sensor(cluster_id="temperature")
    humidity_sensor = make_sensor(sensor_id="sensor-2", cluster_id="humidity")
    manager.create(temperature_sensor)
    manager.create(humidity_sensor)
    manager.add(temperature_sensor)
    manager.add(humidity_sensor)

    assert set(manager.clusters) == {"temperature", "humidity"}
    assert manager.clusters["temperature"].buffers.keys() == {"sensor-1"}
    assert manager.clusters["humidity"].buffers.keys() == {"sensor-2"}


def test_get_returns_cluster_or_missing_ack() -> None:
    manager = ClusterManager()
    manager.create(make_sensor())
    manager.add(make_sensor())

    cluster = manager.get("temperature")
    missing = manager.get("unknown")

    assert isinstance(cluster, Cluster)
    assert isinstance(missing, Ack)
    assert missing.status is Status.FAILED


def test_delete_removes_only_target_cluster() -> None:
    manager = ClusterManager()
    temperature_sensor = make_sensor(cluster_id="temperature")
    humidity_sensor = make_sensor(sensor_id="sensor-2", cluster_id="humidity")
    manager.create(temperature_sensor)
    manager.create(humidity_sensor)
    manager.add(temperature_sensor)
    manager.add(humidity_sensor)

    result = manager.delete("temperature")

    assert result.ok
    assert set(manager.clusters) == {"humidity"}
    assert manager.delete("unknown").status is Status.FAILED


def test_len_returns_number_of_clusters() -> None:
    manager = ClusterManager()
    manager.create(make_sensor(cluster_id="temperature"))
    manager.create(make_sensor(sensor_id="sensor-2", cluster_id="humidity"))

    assert len(manager) == 2
