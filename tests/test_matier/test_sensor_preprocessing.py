from datetime import datetime

from guardian_layer.matier.sensor import Metadata, Sensor
from guardian_layer.matier.SensorPreProcessing import SensorPreProcessing


def make_sensor() -> Sensor:
    return Sensor(
        sensor_id="sensor-1",
        cluster_id="temperature",
        value=20.0,
        unit="C",
        timestamp=datetime(2026, 10, 3, 12, 0, 0),
        metadata=Metadata(packet_order=1, type="temperature"),
    )


def test_data_deduplication_returns_sensor() -> None:
    preprocessing = SensorPreProcessing()
    sensor = make_sensor()

    result = preprocessing.DataDeduplication(sensor)

    assert result is sensor


def test_signal_decoupling_returns_sensor() -> None:
    preprocessing = SensorPreProcessing()
    sensor = make_sensor()

    result = preprocessing.SignalDecoupling(sensor)

    assert result is sensor


def test_feature_engineering_returns_sensor() -> None:
    preprocessing = SensorPreProcessing()
    sensor = make_sensor()

    result = preprocessing.FeatureEngineering(sensor)

    assert result is sensor
