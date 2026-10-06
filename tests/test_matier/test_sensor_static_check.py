from datetime import datetime, timedelta
from unittest.mock import MagicMock

from guardian_layer.matier.sensor import Metadata, Sensor
from guardian_layer.matier.SensorStaticCheck import SensorStaticCheck


def make_sensor(
    sensor_id: str = "sensor-1",
    value: float = 25.0,
    timestamp: datetime | None = None,
    lower_range: float | None = 0.0,
    upper_range: float | None = 50.0,
) -> Sensor:
    return Sensor(
        sensor_id=sensor_id,
        cluster_id="temperature",
        value=value,
        unit="C",
        timestamp=timestamp or datetime.now(),
        metadata=Metadata(
            lat=36.8,
            lon=10.18,
            packet_order=1,
            type="temperature",
            lower_range=lower_range,
            upper_range=upper_range,
        ),
    )


def make_checker() -> tuple[SensorStaticCheck, MagicMock]:
    cluster = MagicMock()
    checker = SensorStaticCheck(cluster)

    return checker, cluster


def test_sort_by_time() -> None:
    checker, _ = make_checker()

    now = datetime.now()

    sensor_1 = make_sensor(
        sensor_id="1",
        timestamp=now + timedelta(seconds=2),
    )

    sensor_2 = make_sensor(
        sensor_id="2",
        timestamp=now,
    )

    sensor_3 = make_sensor(
        sensor_id="3",
        timestamp=now + timedelta(seconds=1),
    )

    result = checker.sortByTime([sensor_1, sensor_2, sensor_3])

    assert result == [
        sensor_2,
        sensor_3,
        sensor_1,
    ]


def test_sort_by_time_empty_list() -> None:
    checker, _ = make_checker()

    assert checker.sortByTime([]) == []


def test_check_range_accepts_valid_value() -> None:
    checker, _ = make_checker()

    sensor = make_sensor(
        value=25,
        lower_range=0,
        upper_range=50,
    )

    assert checker.checkRange(sensor) is True


def test_check_range_rejects_value_above_upper_range() -> None:
    checker, _ = make_checker()

    sensor = make_sensor(
        value=60,
        upper_range=50,
    )

    assert checker.checkRange(sensor) is False


def test_check_range_rejects_value_below_lower_range() -> None:
    checker, _ = make_checker()

    sensor = make_sensor(
        value=-10,
        lower_range=0,
    )

    assert checker.checkRange(sensor) is False


def test_check_range_rejects_when_no_ranges_exist() -> None:
    checker, _ = make_checker()

    sensor = make_sensor(
        lower_range=None,
        upper_range=None,
    )

    assert checker.checkRange(sensor) is False


def test_check_range_rejects_missing_metadata() -> None:
    checker, _ = make_checker()

    sensor = make_sensor()
    sensor.metadata = None

    assert checker.checkRange(sensor) is False


def test_check_continuity_returns_true_for_one_sensor() -> None:
    checker, _ = make_checker()

    sensor = make_sensor()

    result = checker.checkContinuity([sensor])

    assert result is True


def test_check_continuity_accepts_small_gap() -> None:
    checker, _ = make_checker()

    start = datetime.now()

    sensor_1 = make_sensor(
        timestamp=start,
    )

    sensor_2 = make_sensor(
        timestamp=start + timedelta(seconds=0.5),
    )

    result = checker.checkContinuity([sensor_1, sensor_2])

    assert result is True


def test_check_continuity_accepts_exactly_0_6_seconds() -> None:
    checker, _ = make_checker()

    start = datetime.now()

    sensor_1 = make_sensor(
        timestamp=start,
    )

    sensor_2 = make_sensor(
        timestamp=start + timedelta(seconds=0.6),
    )

    result = checker.checkContinuity([sensor_1, sensor_2])

    assert result is True


def test_check_continuity_rejects_gap_above_0_6_seconds() -> None:
    checker, _ = make_checker()

    start = datetime.now()

    sensor_1 = make_sensor(
        timestamp=start,
    )

    sensor_2 = make_sensor(
        timestamp=start + timedelta(seconds=0.7),
    )

    result = checker.checkContinuity([sensor_1, sensor_2])

    assert result is False


def test_check_continuity_groups_readings_by_sensor_id() -> None:
    checker, _ = make_checker()

    start = datetime.now()

    sensor_1_a = make_sensor(
        sensor_id="sensor-1",
        timestamp=start,
    )

    sensor_2 = make_sensor(
        sensor_id="sensor-2",
        timestamp=start + timedelta(seconds=10),
    )

    sensor_1_b = make_sensor(
        sensor_id="sensor-1",
        timestamp=start + timedelta(seconds=0.5),
    )

    result = checker.checkContinuity(
        [
            sensor_1_a,
            sensor_2,
            sensor_1_b,
        ]
    )

    assert result is True


def test_validate_vs_sensor_accepts_when_no_nearby_sensors() -> None:
    checker, cluster = make_checker()

    cluster.get_nearby_sensors.return_value = []

    sensor = make_sensor()

    result = checker.validateVsSensor(sensor)

    assert result is True

    cluster.get_nearby_sensors.assert_called_once_with(
        sensor=sensor,
        radius_meters=200,
    )


def test_validate_vs_sensor_accepts_close_value() -> None:
    checker, cluster = make_checker()

    sensor = make_sensor(
        sensor_id="sensor-1",
        value=25,
    )

    nearby_1 = make_sensor(
        sensor_id="sensor-2",
        value=24,
    )

    nearby_2 = make_sensor(
        sensor_id="sensor-3",
        value=26,
    )

    cluster.get_nearby_sensors.return_value = [
        nearby_1,
        nearby_2,
    ]

    result = checker.validateVsSensor(sensor)

    assert result is True


def test_validate_vs_sensor_accepts_difference_equal_to_10() -> None:
    checker, cluster = make_checker()

    sensor = make_sensor(
        sensor_id="sensor-1",
        value=35,
    )

    nearby = make_sensor(
        sensor_id="sensor-2",
        value=25,
    )

    cluster.get_nearby_sensors.return_value = [
        nearby,
    ]

    result = checker.validateVsSensor(sensor)

    assert result is True


def test_validate_vs_sensor_rejects_large_difference() -> None:
    checker, cluster = make_checker()

    sensor = make_sensor(
        sensor_id="sensor-1",
        value=50,
    )

    nearby_1 = make_sensor(
        sensor_id="sensor-2",
        value=20,
    )

    nearby_2 = make_sensor(
        sensor_id="sensor-3",
        value=22,
    )

    cluster.get_nearby_sensors.return_value = [
        nearby_1,
        nearby_2,
    ]

    result = checker.validateVsSensor(sensor)

    assert result is False
