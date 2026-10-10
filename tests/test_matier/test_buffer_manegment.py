from datetime import datetime
from unittest.mock import patch

import pytest

from guardian_layer.managers.buffer_manger import BufferManager
from guardian_layer.utils.schema import Metadata, Sensor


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


@pytest.fixture(autouse=True)
def mock_validation():
    """Isolate BufferManager tests from static validation rules."""
    with (
        patch.object(
            BufferManager,
            "__init__",
            autospec=False,
        )
        if False
        else patch(
            "guardian_layer.managers.buffer_manger.SensorStaticCheck"
        ) as check_cls
    ):
        check_cls.return_value.checkRange.return_value = True
        check_cls.return_value.validateVsSensor.return_value = True
        yield check_cls


def test_add_sensor_creates_buffer_and_adds_reading(
    manager: BufferManager,
) -> None:
    sensor = make_sensor()

    result = manager.add_sensor(sensor)

    assert result is not None
    assert result.sensor_id == "sensor-1"
    assert result.readings == (sensor,)
    assert manager.get_buffer("sensor-1") is result

    assert "sensor-1" in manager.cluster.buffers
    assert len(manager._arrival_times["sensor-1"]) == 1
    assert "sensor-1" in manager._next_flush_at


def test_add_sensor_reuses_existing_buffer(
    manager: BufferManager,
) -> None:
    sensor_1 = make_sensor(value=25.0)
    sensor_2 = make_sensor(value=30.0)

    buffer_1 = manager.add_sensor(sensor_1)
    buffer_2 = manager.add_sensor(sensor_2)

    assert buffer_1 is not None
    assert buffer_1 is buffer_2

    assert buffer_1.readings == (sensor_1, sensor_2)
    assert len(manager._arrival_times["sensor-1"]) == 2


def test_add_sensor_rejects_wrong_cluster(
    manager: BufferManager,
) -> None:
    sensor = make_sensor(cluster_id="humidity")

    result = manager.add_sensor(sensor)

    assert result is None
    assert len(manager) == 0


def test_add_sensor_rejects_invalid_range(
    manager: BufferManager,
    mock_validation,
) -> None:
    mock_validation.return_value.checkRange.return_value = False

    result = manager.add_sensor(make_sensor())

    assert result is None
    assert len(manager) == 0


def test_add_sensor_rejects_invalid_sensor_validation(
    manager: BufferManager,
    mock_validation,
) -> None:
    mock_validation.return_value.validateVsSensor.return_value = False

    result = manager.add_sensor(make_sensor())

    assert result is None
    assert len(manager) == 0


def test_get_buffer_returns_correct_buffer(
    manager: BufferManager,
) -> None:
    sensor = make_sensor()
    buffer = manager.add_sensor(sensor)

    assert manager.get_buffer("sensor-1") is buffer


def test_get_buffer_returns_none_if_not_found(
    manager: BufferManager,
) -> None:
    assert manager.get_buffer("unknown") is None


def test_get_buffers_returns_all_buffers(
    manager: BufferManager,
) -> None:
    sensor_1 = make_sensor(sensor_id="sensor-1")
    sensor_2 = make_sensor(sensor_id="sensor-2")

    buffer_1 = manager.add_sensor(sensor_1)
    buffer_2 = manager.add_sensor(sensor_2)

    result = manager.get_buffers()

    assert len(result) == 2
    assert buffer_1 in result
    assert buffer_2 in result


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
    manager.add_sensor(make_sensor(sensor_id="sensor-1"))
    manager.add_sensor(make_sensor(sensor_id="sensor-2"))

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

    manager.add_sensor(sensor_1)
    manager.add_sensor(sensor_2)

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
    manager.add_sensor(make_sensor())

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

    buffer = manager.add_sensor(sensor_1)
    manager.add_sensor(sensor_2)
    manager.add_sensor(sensor_3)

    assert buffer is not None

    # At time 100, retain readings from time 90 onward.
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

    # The processing window contains all three readings.
    process.assert_called_once()

    window = process.call_args.args[1]

    assert window.readings == (
        sensor_1,
        sensor_2,
        sensor_3,
    )

    # The active buffer retains only the latest 10 seconds.
    assert buffer.readings == (
        sensor_2,
        sensor_3,
    )

    assert manager._arrival_times["sensor-1"] == [
        92.0,
        98.0,
    ]
    assert manager._next_flush_at["sensor-1"] == 110.0


def test_process_window_sorts_and_checks_continuity(
    manager: BufferManager,
) -> None:
    sensor_1 = make_sensor(value=20.0)
    sensor_2 = make_sensor(value=30.0)

    buffer = manager.add_sensor(sensor_1)
    assert buffer is not None

    buffer.readings = (sensor_2, sensor_1)

    sorted_readings = [sensor_1, sensor_2]

    with (
        patch.object(
            manager.static_check,
            "sortByTime",
            return_value=sorted_readings,
        ) as sort_mock,
        patch.object(
            manager.static_check,
            "checkContinuity",
        ) as continuity_mock,
    ):
        manager._process_window("sensor-1", buffer)

    sort_mock.assert_called_once_with([sensor_2, sensor_1])

    continuity_mock.assert_called_once_with(sorted_readings)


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

    manager.add_sensor(sensor)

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

    manager.add_sensor(nearby)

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

    manager.add_sensor(far_sensor)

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

    manager.add_sensor(other)

    result = manager.get_nearby_sensors(source)

    assert result == []


def test_get_returns_buffer(
    manager: BufferManager,
) -> None:
    sensor = make_sensor()
    buffer = manager.add_sensor(sensor)

    assert manager.get("sensor-1") is buffer


def test_get_returns_none_for_unknown_sensor(
    manager: BufferManager,
) -> None:
    assert manager.get("unknown") is None


def test_add_not_implemented(
    manager: BufferManager,
) -> None:
    with pytest.raises(NotImplementedError):
        manager.add()


def test_delete_not_implemented(
    manager: BufferManager,
) -> None:
    with pytest.raises(NotImplementedError):
        manager.delete()
