from collections import deque
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

from guardian_layer.matier.buffer import SensorBuffer
from guardian_layer.matier.sensor import Metadata, Sensor

BASE_TIME = datetime(2026, 10, 3, 12, 0, 0)


def make_sensor(index: int = 1) -> Sensor:
    return Sensor(
        sensor_id="sensor-1",
        cluster_id="temperature",
        value=20.0 + index,
        unit="C",
        timestamp=BASE_TIME + timedelta(seconds=index * 0.3),
        metadata=Metadata(
            packet_order=index,
            type="temperature",
            lower_range=0.0,
            upper_range=100.0,
        ),
    )


def make_buffer() -> tuple[SensorBuffer, MagicMock, MagicMock, MagicMock]:
    static_check = MagicMock()
    preprocessing = MagicMock()
    executor = MagicMock()
    buffer = SensorBuffer(
        sensor_id="sensor-1",
        sensor_type="temperature",
        static_check=static_check,
        preprocessing=preprocessing,
        executor=executor,
    )
    return buffer, static_check, preprocessing, executor


def test_add_validates_and_stores_sensor() -> None:
    buffer, static_check, _, _ = make_buffer()
    sensor = make_sensor()

    with patch("guardian_layer.matier.buffer.time.monotonic", return_value=100.0):
        result = buffer.add(sensor)

    assert result is True
    assert buffer.get_window() == [sensor]
    assert buffer.next_flush_at == 120.0
    static_check.checkRange.assert_called_once_with(sensor)
    static_check.validateVsSensor.assert_called_once_with(sensor)


def test_add_does_not_reset_first_flush_time() -> None:
    buffer, _, _, _ = make_buffer()

    with patch(
        "guardian_layer.matier.buffer.time.monotonic",
        side_effect=[100.0, 101.0],
    ):
        buffer.add(make_sensor(1))
        buffer.add(make_sensor(2))

    assert buffer.next_flush_at == 120.0
    assert len(buffer) == 2


def test_should_flush() -> None:
    buffer, _, _, _ = make_buffer()
    buffer.next_flush_at = 120.0

    with patch("guardian_layer.matier.buffer.time.monotonic", return_value=119.9):
        assert buffer.should_flush() is False

    with patch("guardian_layer.matier.buffer.time.monotonic", return_value=120.0):
        assert buffer.should_flush() is True


def test_flush_keeps_latest_ten_seconds_and_submits_full_window() -> None:
    buffer, _, _, executor = make_buffer()
    old_sensor = make_sensor(1)
    recent_sensor_1 = make_sensor(2)
    recent_sensor_2 = make_sensor(3)
    buffer.events = deque(
        [
            (80.0, old_sensor),
            (91.0, recent_sensor_1),
            (99.0, recent_sensor_2),
        ]
    )

    with patch("guardian_layer.matier.buffer.time.monotonic", return_value=100.0):
        buffer.flush()

    assert buffer.get_window() == [recent_sensor_1, recent_sensor_2]
    assert buffer.next_flush_at == 110.0
    executor.submit.assert_called_once_with(
        buffer._process_window,
        [old_sensor, recent_sensor_1, recent_sensor_2],
    )


def test_flush_empty_buffer_does_nothing() -> None:
    buffer, _, _, executor = make_buffer()

    with patch("guardian_layer.matier.buffer.time.monotonic", return_value=100.0):
        buffer.flush()

    executor.submit.assert_not_called()


def test_process_window_sorts_then_checks_continuity() -> None:
    buffer, static_check, _, _ = make_buffer()
    window = [make_sensor(2), make_sensor(1)]
    sorted_window = [window[1], window[0]]
    static_check.sortByTime.return_value = sorted_window

    buffer._process_window(window)

    static_check.sortByTime.assert_called_once_with(window)
    static_check.checkContinuity.assert_called_once_with(sorted_window)


def test_get_latest() -> None:
    buffer, _, _, _ = make_buffer()
    first = make_sensor(1)
    second = make_sensor(2)
    buffer.events = deque([(100.0, first), (101.0, second)])

    assert buffer.get_latest() is second


def test_get_latest_returns_none_for_empty_buffer() -> None:
    buffer, _, _, _ = make_buffer()

    assert buffer.get_latest() is None
