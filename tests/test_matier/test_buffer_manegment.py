from datetime import datetime
from unittest.mock import patch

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
    lat: float | None = 36.8,
    lon: float | None = 10.18,
) -> Sensor:
    return Sensor(
        sensor_id=sensor_id,
        cluster_id=cluster_id,
        value=value,
        unit="C",
        timestamp=datetime.now(),
        metadata=Metadata(
            lat=lat,
            lon=lon,
            packet_order=1,
            type=cluster_id,
            lower_range=-20,
            upper_range=60,
        ),
    )


@pytest.fixture
def manager() -> BufferManager:
    return BufferManager("temperature")


def test_add_creates_buffer_and_adds_reading(
    manager: BufferManager,
) -> None:
    sensor = make_sensor()
    result = manager.add(sensor)
    buffer = manager.get("sensor-1")
    assert isinstance(result, Ack)
    assert result.status == Status.SUCCESS
    assert result.ok is True
    assert result.sender == Component.BUFFER
    assert result.receiver == Component.CLUSTER
    assert isinstance(buffer, Buffer)
    assert buffer.sensor_id == "sensor-1"
    assert buffer.readings == (sensor,)
    assert "sensor-1" in manager.cluster.buffers
    assert len(manager._arrival_times["sensor-1"]) == 1
    assert "sensor-1" in manager._next_flush_at


def test_add_reuses_existing_buffer(
    manager: BufferManager,
) -> None:
    sensor_1 = make_sensor(value=25.0)
    sensor_2 = make_sensor(value=30.0)
    result_1 = manager.add(sensor_1)
    buffer_1 = manager.get("sensor-1")
    result_2 = manager.add(sensor_2)
    buffer_2 = manager.get("sensor-1")
    assert result_1.status == Status.SUCCESS
    assert result_2.status == Status.SUCCESS
    assert buffer_1 is buffer_2
    assert isinstance(buffer_2, Buffer)
    assert buffer_2.readings == (sensor_1, sensor_2)
    assert len(manager._arrival_times["sensor-1"]) == 2


def test_add_rejects_wrong_cluster(
    manager: BufferManager,
) -> None:
    sensor = make_sensor(cluster_id="humidity")
    result = manager.add(sensor)
    assert isinstance(result, Ack)
    assert result.status == Status.FAILED
    assert result.ok is False
    assert len(manager) == 0


def test_get_buffer_returns_correct_buffer(
    manager: BufferManager,
) -> None:
    sensor = make_sensor()
    manager.add(sensor)
    buffer = manager.get_buffer("sensor-1")
    assert isinstance(buffer, Buffer)
    assert buffer.readings == (sensor,)


def test_get_buffer_returns_failed_ack_if_not_found(
    manager: BufferManager,
) -> None:
    result = manager.get_buffer("unknown")
    assert isinstance(result, Ack)
    assert not result.ok


def test_get_buffers_returns_all_buffers(
    manager: BufferManager,
) -> None:
    sensor_1 = make_sensor(sensor_id="sensor-1")
    sensor_2 = make_sensor(sensor_id="sensor-2")
    manager.add(sensor_1)
    manager.add(sensor_2)
    result = manager.get_buffers()
    assert len(result) == 2
    assert {buffer.sensor_id for buffer in result} == {
        "sensor-1",
        "sensor-2",
    }


def test_get_cluster_returns_cluster(
    manager: BufferManager,
) -> None:
    cluster = manager.get_cluster()
    assert cluster is manager.cluster
    assert cluster.id == "temperature"
    assert cluster.sensor_type == "temperature"


def test_len_returns_number_of_buffers(
    manager: BufferManager,
) -> None:
    manager.add(make_sensor(sensor_id="sensor-1"))
    manager.add(make_sensor(sensor_id="sensor-2"))
    assert len(manager) == 2


def test_len_when_empty(
    manager: BufferManager,
) -> None:
    assert len(manager) == 0


def test_flush_ready_buffers_only_flushes_ready_ones(
    manager: BufferManager,
) -> None:
    sensor_1 = make_sensor(sensor_id="sensor-1")
    sensor_2 = make_sensor(sensor_id="sensor-2")
    manager.add(sensor_1)
    manager.add(sensor_2)
    with (
        patch(
            "guardian_layer.managers.buffer_manger.time.monotonic",
            return_value=100.0,
        ),
        patch.object(manager, "_process_window") as process,
    ):
        manager._next_flush_at["sensor-1"] = 90.0
        manager._next_flush_at["sensor-2"] = 110.0
        manager.flush_ready_buffers()
    process.assert_called_once()
    args = process.call_args.args
    assert args[0] == "sensor-1"
    assert args[1].readings == (sensor_1,)
    assert manager._next_flush_at["sensor-1"] == 110.0
    assert manager._next_flush_at["sensor-2"] == 110.0


def test_flush_ready_buffers_when_none_ready(
    manager: BufferManager,
) -> None:
    manager.add(make_sensor())
    with (
        patch(
            "guardian_layer.managers.buffer_manger.time.monotonic",
            return_value=100.0,
        ),
        patch.object(manager, "_process_window") as process,
    ):
        manager._next_flush_at["sensor-1"] = 120.0
        manager.flush_ready_buffers()
    process.assert_not_called()


def test_flush_ready_buffers_retains_last_10_seconds(
    manager: BufferManager,
) -> None:
    sensor_1 = make_sensor(value=20.0)
    sensor_2 = make_sensor(value=25.0)
    sensor_3 = make_sensor(value=30.0)
    manager.add(sensor_1)
    manager.add(sensor_2)
    manager.add(sensor_3)
    buffer = manager.get("sensor-1")
    assert isinstance(buffer, Buffer)
    manager._arrival_times["sensor-1"] = [
        80.0,
        92.0,
        98.0,
    ]
    manager._next_flush_at["sensor-1"] = 100.0
    with (
        patch(
            "guardian_layer.managers.buffer_manger.time.monotonic",
            return_value=100.0,
        ),
        patch.object(manager, "_process_window") as process,
    ):
        manager.flush_ready_buffers()
    process.assert_called_once()
    window = process.call_args.args[1]
    assert window.readings == (
        sensor_1,
        sensor_2,
        sensor_3,
    )
    assert buffer.readings == (
        sensor_2,
        sensor_3,
    )
    assert manager._arrival_times["sensor-1"] == [
        92.0,
        98.0,
    ]
    assert manager._next_flush_at["sensor-1"] == 110.0


def test_process_window(
    manager: BufferManager,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sensor_1 = make_sensor(value=20.0)
    sensor_2 = make_sensor(value=30.0)
    manager.add(sensor_1)
    manager.add(sensor_2)
    buffer = manager.get("sensor-1")
    assert isinstance(buffer, Buffer)
    manager._process_window("sensor-1", buffer)
    output = capsys.readouterr().out
    assert "Processing sensor sensor-1: 2 readings" in output


def test_distance_between_same_coordinates_is_zero(
    manager: BufferManager,
) -> None:
    sensor_1 = make_sensor(
        sensor_id="sensor-1",
        lat=36.8,
        lon=10.18,
    )
    sensor_2 = make_sensor(
        sensor_id="sensor-2",
        lat=36.8,
        lon=10.18,
    )
    distance = manager.distance_between_sensors(
        sensor_1,
        sensor_2,
    )
    assert distance == pytest.approx(0.0)


def test_distance_between_close_coordinates(
    manager: BufferManager,
) -> None:
    sensor_1 = make_sensor(
        sensor_id="sensor-1",
        lat=36.8000,
        lon=10.1800,
    )
    sensor_2 = make_sensor(
        sensor_id="sensor-2",
        lat=36.8005,
        lon=10.1800,
    )
    distance = manager.distance_between_sensors(
        sensor_1,
        sensor_2,
    )
    assert distance is not None
    assert 40 < distance < 70


def test_distance_returns_none_when_coordinates_missing(
    manager: BufferManager,
) -> None:
    sensor_1 = make_sensor(lat=None)
    sensor_2 = make_sensor(sensor_id="sensor-2")
    distance = manager.distance_between_sensors(
        sensor_1,
        sensor_2,
    )
    assert distance is None


def test_get_nearby_sensors_excludes_self(
    manager: BufferManager,
) -> None:
    sensor = make_sensor(sensor_id="sensor-1")
    manager.add(sensor)
    result = manager.get_nearby_sensors(sensor)
    assert result == []


def test_get_nearby_sensors_returns_close_sensor(
    manager: BufferManager,
) -> None:
    source = make_sensor(
        sensor_id="sensor-1",
        lat=36.8,
        lon=10.18,
    )
    nearby = make_sensor(
        sensor_id="sensor-2",
        lat=36.8005,
        lon=10.18,
    )
    manager.add(nearby)
    result = manager.get_nearby_sensors(
        source,
        radius_meters=200,
    )
    assert result == [nearby]


def test_get_nearby_sensors_excludes_far_sensor(
    manager: BufferManager,
) -> None:
    source = make_sensor(
        sensor_id="sensor-1",
        lat=36.8,
        lon=10.18,
    )
    far_sensor = make_sensor(
        sensor_id="sensor-2",
        lat=37.0,
        lon=10.18,
    )
    manager.add(far_sensor)
    result = manager.get_nearby_sensors(
        source,
        radius_meters=200,
    )
    assert result == []


def test_get_nearby_sensors_ignores_missing_coordinates(
    manager: BufferManager,
) -> None:
    source = make_sensor(sensor_id="sensor-1")
    other = make_sensor(
        sensor_id="sensor-2",
        lat=None,
    )
    manager.add(other)
    result = manager.get_nearby_sensors(source)
    assert result == []


def test_get_returns_buffer(
    manager: BufferManager,
) -> None:
    sensor = make_sensor()
    manager.add(sensor)
    buffer = manager.get("sensor-1")
    assert isinstance(buffer, Buffer)
    assert buffer.readings == (sensor,)


def test_get_returns_failed_ack_for_unknown_sensor(
    manager: BufferManager,
) -> None:
    result = manager.get("unknown")
    assert isinstance(result, Ack)
    assert result.status == Status.FAILED


def test_delete_existing_buffer(
    manager: BufferManager,
) -> None:
    sensor = make_sensor()
    manager.add(sensor)
    result = manager.delete("sensor-1")
    assert isinstance(result, Ack)
    assert result.status == Status.SUCCESS
    assert result.ok is True
    assert isinstance(manager.get("sensor-1"), Ack)
    assert "sensor-1" not in manager._arrival_times
    assert "sensor-1" not in manager._next_flush_at
    assert len(manager) == 0


def test_delete_nonexistent_buffer(
    manager: BufferManager,
) -> None:
    result = manager.delete("unknown")
    assert isinstance(result, Ack)
    assert result.status == Status.FAILED
    assert result.ok is False
    assert len(manager) == 0


def test_delete_only_target_buffer(
    manager: BufferManager,
) -> None:
    manager.add(make_sensor(sensor_id="sensor-1"))
    manager.add(make_sensor(sensor_id="sensor-2"))
    result = manager.delete("sensor-1")
    assert result.status == Status.SUCCESS
    assert isinstance(manager.get("sensor-1"), Ack)
    assert isinstance(manager.get("sensor-2"), Buffer)
    assert len(manager) == 1


def test_validate_existing_buffer(manager: BufferManager) -> None:
    manager.add(make_sensor())
    result = manager.validate("sensor-1")
    assert isinstance(result, Ack)
    assert result.status == Status.SUCCESS
    assert result.ok


def test_validate_missing_buffer(manager: BufferManager) -> None:
    result = manager.validate("unknown")
    assert isinstance(result, Ack)
    assert result.status == Status.FAILED
    assert not result.ok


def test_create_new_buffer(manager: BufferManager) -> None:
    sensor = make_sensor()
    result = manager.create(sensor)
    assert isinstance(result, Buffer)
    assert result.readings == (sensor,)
    assert manager.get("sensor-1") is result
    assert len(manager._arrival_times["sensor-1"]) == 1


def test_create_does_not_modify_existing_buffer(manager: BufferManager) -> None:
    first = make_sensor(value=20.0)
    second = make_sensor(value=30.0)
    created = manager.create(first)
    result = manager.create(second)
    assert isinstance(created, Buffer)
    assert result is None
    assert created.readings == (first,)
    assert len(manager._arrival_times["sensor-1"]) == 1


def test_create_rejects_wrong_cluster(manager: BufferManager) -> None:
    result = manager.create(make_sensor(cluster_id="humidity"))
    assert result is None
    assert len(manager) == 0
