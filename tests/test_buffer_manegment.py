from ..src.guardian_layer.matier.buffer_manegment import BufferManager
from ..src.guardian_layer.matier.sensor import Metadata, Sensor


def make_sensor(
    sensor_id: str, sensor_type: str | None = None, value: float = 10.0
) -> Sensor:
    metadata = Metadata(type=sensor_type) if sensor_type is not None else None
    return Sensor(
        sensorId=sensor_id,
        value=value,
        unit="C",
        timestamp="2026-10-02T18:00:00Z",
        metadata=metadata,
    )


def test_add_sensor_creates_buffer_and_cluster():
    manager = BufferManager()

    sensor = make_sensor("sensor-1", "temperature")
    buffer = manager.add_sensor(sensor)

    assert buffer.sensor_id == "sensor-1"
    assert buffer.sensor_type == "temperature"
    assert manager.buffers_by_sensor["sensor-1"] is buffer
    assert manager.clusters["temperature"]["sensor-1"] is buffer
    assert len(buffer) == 1


def test_add_sensor_reuses_existing_buffer():
    manager = BufferManager()

    first = make_sensor("sensor-1", "temperature", 10.0)
    second = make_sensor("sensor-1", "temperature", 20.0)

    first_buffer = manager.add_sensor(first)
    second_buffer = manager.add_sensor(second)

    assert first_buffer is second_buffer
    assert len(first_buffer) == 2
    assert [sensor.value for sensor in first_buffer.get_window()] == [10.0, 20.0]


def test_sensor_without_type_goes_to_unknown_cluster():
    manager = BufferManager()

    sensor = make_sensor("sensor-2")
    buffer = manager.add_sensor(sensor)

    assert buffer.sensor_type == "unknown"
    assert manager.clusters["unknown"]["sensor-2"] is buffer
