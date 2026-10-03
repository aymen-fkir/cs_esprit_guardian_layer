from datetime import datetime, timedelta
from unittest.mock import MagicMock

import pytest

from guardian_layer.matier.sensor import Metadata, Sensor
from guardian_layer.matier.SensorStaticCheck import SensorStaticCheck

BASE_TIME = datetime(2026, 10, 3, 12, 0, 0)


def make_sensor(
    sensor_id: str = "sensor-1",
    value: float = 20.0,
    offset_seconds: float = 0.0,
    lower_range: float | None = 0.0,
    upper_range: float | None = 100.0,
) -> Sensor:
    return Sensor(
        sensor_id=sensor_id,
        cluster_id="temperature",
        value=value,
        unit="C",
        timestamp=BASE_TIME + timedelta(seconds=offset_seconds),
        metadata=Metadata(
            lat=36.8065,
            lon=10.1815,
            packet_order=1,
            type="temperature",
            lower_range=lower_range,
            upper_range=upper_range,
        ),
    )


def make_checker() -> tuple[SensorStaticCheck, MagicMock]:
    cluster = MagicMock()
    cluster.get_nearby_sensors.return_value = []
    return SensorStaticCheck(cluster), cluster


def test_sort_by_time() -> None:
    checker, _ = make_checker()
    late = make_sensor(offset_seconds=1.0)
    early = make_sensor(offset_seconds=0.0)
    middle = make_sensor(offset_seconds=0.5)

    result = checker.sortByTime([late, early, middle])

    assert result == [early, middle, late]


def test_sort_by_time_empty_list() -> None:
    checker, _ = make_checker()

    assert checker.sortByTime([]) == []


def test_check_range_accepts_valid_value() -> None:
    checker, _ = make_checker()

    checker.checkRange(make_sensor(value=50.0))


def test_check_range_rejects_value_above_upper_range() -> None:
    checker, _ = make_checker()

    with pytest.raises(ValueError, match="value too high"):
        checker.checkRange(make_sensor(value=101.0))


def test_check_range_rejects_value_below_lower_range() -> None:
    checker, _ = make_checker()

    with pytest.raises(ValueError, match="value too low"):
        checker.checkRange(make_sensor(value=-1.0))


def test_check_continuity_accepts_gap_of_0_6_seconds_or_less() -> None:
    checker, _ = make_checker()
    readings = [
        make_sensor(offset_seconds=0.0),
        make_sensor(offset_seconds=0.3),
        make_sensor(offset_seconds=0.6),
    ]

    checker.checkContinuity(readings)


def test_check_continuity_rejects_gap_above_0_6_seconds() -> None:
    checker, _ = make_checker()
    readings = [
        make_sensor(offset_seconds=0.0),
        make_sensor(offset_seconds=0.7),
    ]

    with pytest.raises(ValueError, match="Missing data for sensor sensor-1"):
        checker.checkContinuity(readings)


def test_check_continuity_groups_readings_by_sensor_id() -> None:
    checker, _ = make_checker()
    readings = [
        make_sensor(sensor_id="sensor-1", offset_seconds=0.0),
        make_sensor(sensor_id="sensor-2", offset_seconds=10.0),
    ]

    checker.checkContinuity(readings)


def test_validate_vs_sensor_accepts_when_no_nearby_sensors() -> None:
    checker, cluster = make_checker()
    sensor = make_sensor(value=50.0)
    cluster.get_nearby_sensors.return_value = []

    checker.validateVsSensor(sensor)

    cluster.get_nearby_sensors.assert_called_once_with(
        sensor=sensor,
        radius_meters=200,
    )


def test_validate_vs_sensor_accepts_close_value() -> None:
    checker, cluster = make_checker()
    sensor = make_sensor(sensor_id="sensor-1", value=25.0)
    cluster.get_nearby_sensors.return_value = [
        make_sensor(sensor_id="sensor-2", value=20.0),
        make_sensor(sensor_id="sensor-3", value=24.0),
    ]

    checker.validateVsSensor(sensor)


def test_validate_vs_sensor_rejects_large_difference() -> None:
    checker, cluster = make_checker()
    sensor = make_sensor(sensor_id="sensor-1", value=50.0)
    cluster.get_nearby_sensors.return_value = [
        make_sensor(sensor_id="sensor-2", value=20.0),
        make_sensor(sensor_id="sensor-3", value=22.0),
    ]

    with pytest.raises(ValueError, match="inconsistent with nearby sensors"):
        checker.validateVsSensor(sensor)
