from datetime import datetime

import pytest

from guardian_layer.managers.buffer_manger import BufferManager
from guardian_layer.utils.schema import (
    Ack,
    Buffer,
    Component,
    Metadata,
    Sensor,
    Status,
)


def make_sensor(
    sensor_id: str = "sensor-1",
    cluster_id: str = "temperature",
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
            type=cluster_id,
            lower_range=-20,
            upper_range=60,
        ),
    )


@pytest.fixture
def manager() -> BufferManager:
    return BufferManager("temperature")


def test_create_stores_buffer_in_manager_dictionary(manager: BufferManager) -> None:
    sensor = make_sensor()

    buffer = manager.create(sensor)

    assert isinstance(buffer, Buffer)
    assert manager.buffers == {"sensor-1": buffer}
    assert buffer.readings == (sensor,)


def test_create_does_not_replace_existing_buffer(manager: BufferManager) -> None:
    first = make_sensor(value=20.0)
    second = make_sensor(value=30.0)
    original = manager.create(first)

    result = manager.create(second)

    assert result is None
    assert manager.buffers["sensor-1"] is original
    assert original is not None
    assert original.readings == (first,)


def test_create_rejects_sensor_from_another_cluster(
    manager: BufferManager,
) -> None:
    assert manager.create(make_sensor(cluster_id="humidity")) is None
    assert manager.buffers == {}


def test_add_creates_buffer_when_missing(manager: BufferManager) -> None:
    sensor = make_sensor()

    result = manager.add(sensor)

    assert result.ok
    assert manager.buffers["sensor-1"].readings == (sensor,)
    assert result.sender == Component.BUFFER
    assert result.receiver == Component.CLUSTER


def test_add_appends_reading_to_existing_buffer(manager: BufferManager) -> None:
    first = make_sensor(value=20.0)
    second = make_sensor(value=30.0)
    manager.create(first)

    result = manager.add(second)

    assert result.ok
    assert manager.buffers["sensor-1"].readings == (first, second)


def test_add_rejects_sensor_from_another_cluster(manager: BufferManager) -> None:
    result = manager.add(make_sensor(cluster_id="humidity"))

    assert not result.ok
    assert manager.buffers == {}


def test_validate_checks_buffer_existence(manager: BufferManager) -> None:
    missing = manager.validate("sensor-1")
    manager.create(make_sensor())
    existing = manager.validate("sensor-1")

    assert isinstance(missing, Ack)
    assert missing.status is Status.FAILED
    assert existing.status is Status.SUCCESS


def test_get_returns_buffer_or_missing_ack(manager: BufferManager) -> None:
    sensor = make_sensor()
    manager.create(sensor)

    assert manager.get("sensor-1") is manager.buffers["sensor-1"]
    missing = manager.get("unknown")
    assert isinstance(missing, Ack)
    assert not missing.ok


def test_delete_removes_only_requested_buffer(manager: BufferManager) -> None:
    manager.create(make_sensor(sensor_id="sensor-1"))
    manager.create(make_sensor(sensor_id="sensor-2"))

    result = manager.delete("sensor-1")

    assert result.ok
    assert set(manager.buffers) == {"sensor-2"}
    assert manager.delete("unknown").status is Status.FAILED
