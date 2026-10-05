from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from guardian_layer.matier.buffer_manegment import BufferManager
from guardian_layer.matier.sensor import Metadata, Sensor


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


def test_add_sensor_creates_buffer_and_adds_reading() -> None:
    executor = MagicMock()
    manager = BufferManager("temperature", executor)

    sensor = make_sensor()

    with patch("guardian_layer.matier.buffer_manegment.SensorBuffer") as buffer_cls:
        fake_buffer = buffer_cls.return_value

        result = manager.add_sensor(sensor)

        buffer_cls.assert_called_once()

        fake_buffer.add.assert_called_once_with(sensor)

        assert result is fake_buffer
        assert manager.get_buffer("sensor-1") is fake_buffer


def test_add_sensor_reuses_existing_buffer() -> None:
    manager = BufferManager("temperature", MagicMock())

    sensor_1 = make_sensor(sensor_id="sensor-1", value=30.0)

    fake_buffer = MagicMock()

    manager._buffers["sensor-1"] = fake_buffer

    result = manager.add_sensor(sensor_1)

    assert result is fake_buffer

    fake_buffer.add.assert_called_once_with(sensor_1)


def test_add_sensor_rejects_wrong_cluster() -> None:
    manager = BufferManager("temperature", MagicMock())

    sensor = make_sensor(
        cluster_id="humidity",
    )

    with pytest.raises(
        ValueError,
        match="does not match manager cluster",
    ):
        manager.add_sensor(sensor)


def test_get_buffer_returns_correct_buffer() -> None:
    manager = BufferManager("temperature", MagicMock())

    buffer = MagicMock()

    manager._buffers["sensor-1"] = buffer

    assert manager.get_buffer("sensor-1") is buffer


def test_get_buffer_returns_none_if_not_found() -> None:
    manager = BufferManager("temperature", MagicMock())

    assert manager.get_buffer("unknown") is None


def test_get_buffers_returns_all_buffers() -> None:
    manager = BufferManager("temperature", MagicMock())

    buffer_1 = MagicMock()
    buffer_2 = MagicMock()

    manager._buffers = {
        "sensor-1": buffer_1,
        "sensor-2": buffer_2,
    }

    result = manager.get_buffers()

    assert len(result) == 2
    assert buffer_1 in result
    assert buffer_2 in result


def test_len_returns_number_of_buffers() -> None:
    manager = BufferManager("temperature", MagicMock())

    manager._buffers = {
        "sensor-1": MagicMock(),
        "sensor-2": MagicMock(),
    }

    assert len(manager) == 2


def test_flush_ready_buffers_only_flushes_ready_ones() -> None:
    manager = BufferManager("temperature", MagicMock())

    ready_buffer = MagicMock()
    ready_buffer.should_flush.return_value = True

    not_ready_buffer = MagicMock()
    not_ready_buffer.should_flush.return_value = False

    manager._buffers = {
        "sensor-1": ready_buffer,
        "sensor-2": not_ready_buffer,
    }

    manager.flush_ready_buffers()

    ready_buffer.flush.assert_called_once_with()
    not_ready_buffer.flush.assert_not_called()


def test_distance_between_same_coordinates_is_zero() -> None:
    manager = BufferManager("temperature", MagicMock())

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


def test_distance_between_close_coordinates() -> None:
    manager = BufferManager("temperature", MagicMock())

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


def test_distance_returns_none_when_coordinates_missing() -> None:
    manager = BufferManager("temperature", MagicMock())

    sensor_1 = make_sensor(
        sensor_id="sensor-1",
        lat=None,
    )

    sensor_2 = make_sensor(
        sensor_id="sensor-2",
    )

    distance = manager.distance_between_sensors(
        sensor_1,
        sensor_2,
    )

    assert distance is None


def test_get_nearby_sensors_excludes_self() -> None:
    manager = BufferManager("temperature", MagicMock())

    sensor = make_sensor(
        sensor_id="sensor-1",
    )

    own_buffer = MagicMock()
    own_buffer.sensor_id = "sensor-1"
    own_buffer.get_latest.return_value = sensor

    manager._buffers = {
        "sensor-1": own_buffer,
    }

    result = manager.get_nearby_sensors(sensor)

    assert result == []


def test_get_nearby_sensors_returns_close_sensor() -> None:
    manager = BufferManager("temperature", MagicMock())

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

    buffer = MagicMock()
    buffer.sensor_id = "sensor-2"
    buffer.get_latest.return_value = nearby

    manager._buffers = {
        "sensor-2": buffer,
    }

    result = manager.get_nearby_sensors(
        source,
        radius_meters=200,
    )

    assert result == [nearby]


def test_get_nearby_sensors_excludes_far_sensor() -> None:
    manager = BufferManager("temperature", MagicMock())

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

    buffer = MagicMock()
    buffer.sensor_id = "sensor-2"
    buffer.get_latest.return_value = far_sensor

    manager._buffers = {
        "sensor-2": buffer,
    }

    result = manager.get_nearby_sensors(
        source,
        radius_meters=200,
    )

    assert result == []


def test_get_nearby_sensors_ignores_missing_coordinates() -> None:
    manager = BufferManager("temperature", MagicMock())

    source = make_sensor(
        sensor_id="sensor-1",
    )

    other = make_sensor(
        sensor_id="sensor-2",
        lat=None,
    )

    buffer = MagicMock()
    buffer.sensor_id = "sensor-2"
    buffer.get_latest.return_value = other

    manager._buffers = {
        "sensor-2": buffer,
    }

    result = manager.get_nearby_sensors(source)

    assert result == []
