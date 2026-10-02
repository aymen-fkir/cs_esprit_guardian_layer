from ..src.guardian_layer.matier import buffer as buffer_module
from ..src.guardian_layer.matier.buffer import SensorBuffer
from ..src.guardian_layer.matier.sensor import Sensor


def make_sensor(value: float, timestamp: str) -> Sensor:
    return Sensor(
        sensorId="sensor-1",
        value=value,
        unit="C",
        timestamp=timestamp,
    )


def test_buffer_flushes_after_20_seconds_and_removes_first_10_seconds(monkeypatch):
    """
    The buffer uses arrival time (time.monotonic), not Sensor.timestamp.

    At t=20 the first window expires. Calling slide() removes events that
    arrived before t=10 and schedules the next flush for t=30.
    """
    clock = {"now": 0.0}
    monkeypatch.setattr(
        buffer_module.time,
        "monotonic",
        lambda: clock["now"],
    )

    buffer = SensorBuffer(
        sensor_id="sensor-1",
        sensor_type="temperature",
    )

    # Sensor timestamps are intentionally unrelated to arrival order.
    buffer.add(make_sensor(10.0, "2099-01-01T00:00:00Z"))  # arrival t=0

    clock["now"] = 5.0
    buffer.add(make_sensor(20.0, "2000-01-01T00:00:00Z"))  # arrival t=5

    clock["now"] = 10.0
    buffer.add(make_sensor(30.0, "1990-01-01T00:00:00Z"))  # arrival t=10

    clock["now"] = 15.0
    buffer.add(make_sensor(40.0, "2100-01-01T00:00:00Z"))  # arrival t=15

    # The first flush is 20 seconds after the first arrival.
    clock["now"] = 19.9
    assert buffer.should_flush() is False

    clock["now"] = 20.0
    assert buffer.should_flush() is True
    assert [sensor.value for sensor in buffer.get_window()] == [
        10.0,
        20.0,
        30.0,
        40.0,
    ]

    buffer.slide()

    # Events from the first 10 seconds (t=0 and t=5) are removed.
    # The event exactly at t=10 remains because slide() removes arrival < 10.
    assert [sensor.value for sensor in buffer.get_window()] == [30.0, 40.0]
    assert len(buffer) == 2

    # After sliding at t=20, the next flush is scheduled 10 seconds later.
    assert buffer.next_flush_at == 30.0

    clock["now"] = 29.9
    assert buffer.should_flush() is False

    clock["now"] = 30.0
    assert buffer.should_flush() is True
