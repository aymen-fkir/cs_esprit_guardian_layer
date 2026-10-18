from datetime import UTC, datetime, timedelta
from unittest.mock import patch

import pytest

from guardian_layer.managers.buffer_manger import BufferManager
from guardian_layer.utils.schema import Anomalies, Metadata, Sensor
from guardian_layer.utils.sensor_verification import verify_sensor


def make_sensor(
    *,
    value: float = 100.0,
    sensor_type: str = "water_level",
    unit: str = "cm",
    sensor_id: str = "sensor-1",
    cluster_id: str = "water_level",
    timestamp: datetime | None = None,
    lat: float | None = 36.8,
    lon: float | None = 10.18,
    lower_range: float | None = 0.0,
    upper_range: float | None = 300.0,
    packet_order: int = 1,
) -> Sensor:
    return Sensor(
        sensor_id=sensor_id,
        cluster_id=cluster_id,
        value=value,
        unit=unit,
        timestamp=timestamp or datetime.now(UTC),
        metadata=Metadata(
            lat=lat,
            lon=lon,
            packet_order=packet_order,
            type=sensor_type,
            lower_range=lower_range,
            upper_range=upper_range,
        ),
    )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_are_rejected(value: float) -> None:
    result = verify_sensor(make_sensor(value=value))
    assert not result.valid
    assert "value must be finite" in result.errors


@pytest.mark.parametrize(
    ("lower", "upper"),
    [(0.0, 0.0), (2.0, 1.0), (float("-inf"), 10.0), (0.0, float("inf"))],
)
def test_invalid_ranges_are_reported(lower: float, upper: float) -> None:
    result = verify_sensor(make_sensor(lower_range=lower, upper_range=upper))
    assert not result.valid
    assert any("range" in error for error in result.errors)


def test_valid_and_single_range_bounds_are_accepted() -> None:
    assert verify_sensor(make_sensor(lower_range=0.0, upper_range=300.0)).valid
    assert verify_sensor(make_sensor(lower_range=100.0, upper_range=None)).valid
    assert verify_sensor(make_sensor(lower_range=None, upper_range=100.0)).valid


@pytest.mark.parametrize(("lat", "lon"), [(-90.0, -180.0), (90.0, 180.0)])
def test_coordinate_bounds_are_inclusive(lat: float, lon: float) -> None:
    assert verify_sensor(make_sensor(lat=lat, lon=lon)).valid


@pytest.mark.parametrize(
    ("lat", "lon", "error"),
    [
        (90.01, 0.0, "lat"),
        (-90.01, 0.0, "lat"),
        (0.0, 180.01, "lon"),
        (0.0, -180.01, "lon"),
        (36.8, None, "provided together"),
        (None, 10.18, "provided together"),
    ],
)
def test_invalid_coordinates_are_rejected(
    lat: float | None, lon: float | None, error: str
) -> None:
    result = verify_sensor(make_sensor(lat=lat, lon=lon))
    assert not result.valid
    assert any(error in message for message in result.errors)


@pytest.mark.parametrize(
    ("field", "value"),
    [("sensor_id", "  "), ("cluster_id", ""), ("unit", "\t")],
)
def test_blank_required_strings_are_rejected(field: str, value: str) -> None:
    result = verify_sensor(make_sensor(**{field: value}))
    assert not result.valid
    assert any(field in error for error in result.errors)


def test_future_timestamp_is_rejected() -> None:
    future = datetime.now(UTC) + timedelta(seconds=1)
    result = verify_sensor(make_sensor(timestamp=future))
    assert "timestamp must not be in the future" in result.errors


def test_negative_packet_order_is_rejected() -> None:
    result = verify_sensor(make_sensor(packet_order=-1))
    assert "packet_order must be a non-negative integer" in result.errors


@pytest.mark.parametrize("value", [0.0, 300.0])
def test_water_level_physical_limits_are_inclusive(value: float) -> None:
    sensor = make_sensor(value=value, lower_range=None, upper_range=None)
    assert verify_sensor(sensor).valid
    assert verify_sensor(sensor).anomalies == ()


def test_water_level_unit_must_match() -> None:
    result = verify_sensor(make_sensor(unit="m"))
    assert not result.valid
    assert any("unit" in error for error in result.errors)


@pytest.mark.parametrize("sensor_type", ["power_load", "air_quality"])
def test_skipped_sensor_types_get_general_checks_only(sensor_type: str) -> None:
    result = verify_sensor(
        make_sensor(
            sensor_type=sensor_type,
            unit="unspecified",
            lower_range=None,
            upper_range=None,
        )
    )
    assert result.valid


def test_unknown_type_is_rejected() -> None:
    result = verify_sensor(make_sensor(sensor_type="unknown"))
    assert not result.valid
    assert any("unknown sensor type" in error for error in result.errors)


def test_out_of_range_is_flagged_but_not_rejected() -> None:
    result = verify_sensor(make_sensor(value=301.0))
    assert result.valid
    assert result.anomalies == (Anomalies.OUT_OF_RANGE,)


def test_all_failed_checks_are_returned() -> None:
    sensor = make_sensor(
        value=float("nan"),
        sensor_id=" ",
        cluster_id="",
        unit=" ",
        timestamp=datetime.now(UTC) + timedelta(days=1),
        lat=91.0,
        lon=None,
        lower_range=3.0,
        upper_range=2.0,
        packet_order=-1,
    )
    errors = verify_sensor(sensor).errors
    assert len(errors) >= 9
    assert any("value" in error for error in errors)
    assert any("sensor_id" in error for error in errors)
    assert any("cluster_id" in error for error in errors)
    assert any("unit" in error for error in errors)
    assert any("timestamp" in error for error in errors)
    assert any("lat" in error for error in errors)
    assert any("provided together" in error for error in errors)
    assert any("packet_order" in error for error in errors)
    assert any("upper_range" in error for error in errors)


def test_buffer_rejects_bad_reading_logs_reason_and_flags_anomaly() -> None:
    manager = BufferManager()
    bad_sensor = make_sensor(sensor_id="verify-logging-test", value=float("nan"))
    with patch("guardian_layer.managers.buffer_manger.logger.warning") as warning:
        rejected = manager.add(bad_sensor)

    assert not rejected.ok
    assert "value must be finite" in rejected.detail
    assert manager.buffers == {}
    warning.assert_called_once()
    assert warning.call_args.kwargs["sensor_id"] == "verify-logging-test"
    assert "value must be finite" in warning.call_args.kwargs["reason"]

    anomaly = make_sensor(value=301.0)
    assert manager.add(anomaly).ok
    assert manager.buffers["sensor-1"].readings == [anomaly]
    assert anomaly.quality_flags == [Anomalies.OUT_OF_RANGE]


def test_valid_reading_is_buffered_unchanged() -> None:
    manager = BufferManager()
    sensor = make_sensor(value=150.0)
    assert manager.add(sensor).ok
    assert manager.buffers["sensor-1"].readings[0] is sensor
    assert sensor.quality_flags == []
