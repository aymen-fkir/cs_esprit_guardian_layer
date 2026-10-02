from ..src.guardian_layer.matier.sensor import Metadata, Sensor


def test_metadata_creation():
    metadata = Metadata(
        lon=10.18,
        lat=36.80,
        rank=1,
        type="temperature",
        upper_range=50.0,
        lower_range=-10.0,
    )

    assert metadata.lon == 10.18
    assert metadata.lat == 36.80
    assert metadata.rank == 1
    assert metadata.type == "temperature"
    assert metadata.upper_range == 50.0
    assert metadata.lower_range == -10.0


def test_sensor_creation_with_metadata():
    metadata = Metadata(type="temperature")

    sensor = Sensor(
        sensorId="sensor-1",
        value=25.5,
        unit="C",
        timestamp="2026-10-02T18:00:00Z",
        metadata=metadata,
    )

    assert sensor.sensorId == "sensor-1"
    assert sensor.value == 25.5
    assert sensor.unit == "C"
    assert sensor.timestamp == "2026-10-02T18:00:00Z"
    assert sensor.metadata is not None
    assert sensor.metadata.type == "temperature"


def test_sensor_creation_without_metadata():
    sensor = Sensor(
        sensorId="sensor-2",
        value=60.0,
        unit="%",
        timestamp="2026-10-02T18:00:00Z",
    )

    assert sensor.metadata is None
