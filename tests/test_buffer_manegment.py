from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from guardian_layer.matier.buffer_manegment import BufferManager
from guardian_layer.matier.sensor import Metadata, Sensor


def make_sensor(
    sensor_id: str = "sensor-1",
    cluster_id: str = "temperature",
    lat: float | None = 36.8065,
    lon: float | None = 10.1815,
    value: float = 20.0,
) -> Sensor:
    return Sensor(
        sensor_id=sensor_id,
        cluster_id=cluster_id,
        value=value,
        unit="C",
        timestamp=datetime(2026, 10, 3, 12, 0, 0),
        metadata=Metadata(
            lat=lat,
            lon=lon,
            packet_order=1,
            type=cluster_id,
            lower_range=0.0,
            upper_range=100.0,
        ),
    )


def test_add_sensor_creates_buffer_and_adds_reading() -> None:
    executor = MagicMock()
    manager = BufferManager("temperature", executor)
    sensor = make_sensor()

    with patch("guardian_layer.matier.buffer_manegment.SensorBuffer") as buffer_cls:
        buffer = buffer_cls.return_value
        result = manager.add_sensor(sensor)

    assert result is buffer
    buffer_cls.assert_called_once()
    buffer.add.assert_called_once_with(sensor)
    assert manager.get_buffer("sensor-1") is buffer
    assert len(manager) == 1


def test_add_sensor_reuses_existing_buffer_for_same_sensor() -> None:
    executor = MagicMock()
    manager = BufferManager("temperature", executor)
    existing_buffer = MagicMock()
    manager._buffers["sensor-1"] = existing_buffer
    sensor = make_sensor(sensor_id="sensor-1")

    result = manager.add_sensor(sensor)

    assert result is existing_buffer
    existing_buffer.add.assert_called_once_with(sensor)
    assert len(manager) == 1


def test_add_sensor_rejects_wrong_cluster() -> None:
    manager = BufferManager("temperature", MagicMock())
    sensor = make_sensor(cluster_id="humidity")

    with pytest.raises(ValueError, match="does not match manager cluster"):
        manager.add_sensor(sensor)


def test_get_buffers_returns_all_buffers() -> None:
    manager = BufferManager("temperature", MagicMock())
    buffer_1 = MagicMock()
    buffer_2 = MagicMock()
    manager._buffers = {"sensor-1": buffer_1, "sensor-2": buffer_2}

    assert manager.get_buffers() == [buffer_1, buffer_2]


def test_flush_ready_buffers_only_flushes_ready_ones() -> None:
    manager = BufferManager("temperature", MagicMock())
    ready = MagicMock()
    not_ready = MagicMock()
    ready.should_flush.return_value = True
    not_ready.should_flush.return_value = False
    manager._buffers = {"sensor-1": ready, "sensor-2": not_ready}

    manager.flush_ready_buffers()

    ready.flush.assert_called_once_with()
    not_ready.flush.assert_not_called()


def test_distance_between_same_coordinates_is_zero() -> None:
    manager = BufferManager("temperature", MagicMock())
    sensor_1 = make_sensor(sensor_id="sensor-1")
    sensor_2 = make_sensor(sensor_id="sensor-2")

    assert manager.distance_between_sensors(sensor_1, sensor_2) == pytest.approx(0.0)


def test_distance_between_close_coordinates() -> None:
    manager = BufferManager("temperature", MagicMock())
    sensor_1 = make_sensor(sensor_id="sensor-1", lat=0.0, lon=0.0)
    sensor_2 = make_sensor(sensor_id="sensor-2", lat=0.0, lon=0.001)

    distance = manager.distance_between_sensors(sensor_1, sensor_2)

    assert distance == pytest.approx(111.2, rel=0.02)


def test_distance_requires_coordinates() -> None:
    manager = BufferManager("temperature", MagicMock())
    sensor_1 = make_sensor(sensor_id="sensor-1", lat=None)
    sensor_2 = make_sensor(sensor_id="sensor-2")

    with pytest.raises(ValueError, match="coordinates are missing"):
        manager.distance_between_sensors(sensor_1, sensor_2)


def test_get_nearby_sensors_excludes_self_and_far_sensors() -> None:
    manager = BufferManager("temperature", MagicMock())
    target = make_sensor(sensor_id="sensor-1")
    nearby = make_sensor(sensor_id="sensor-2")
    far = make_sensor(sensor_id="sensor-3")

    own_buffer = MagicMock(sensor_id="sensor-1")
    nearby_buffer = MagicMock(sensor_id="sensor-2")
    far_buffer = MagicMock(sensor_id="sensor-3")
    nearby_buffer.get_latest.return_value = nearby
    far_buffer.get_latest.return_value = far
    manager._buffers = {
        "sensor-1": own_buffer,
        "sensor-2": nearby_buffer,
        "sensor-3": far_buffer,
    }

    with patch.object(
        manager,
        "distance_between_sensors",
        side_effect=[100.0, 500.0],
    ):
        result = manager.get_nearby_sensors(target, radius_meters=200)

    assert result == [nearby]
    own_buffer.get_latest.assert_not_called()
