from datetime import UTC, datetime

import pytest
from message_factory import make_reading

from guardian_layer.pipelines.static_check import StaticCheck
from guardian_layer.utils.config import StaticCheckSettings

WINDOW_END = datetime(2026, 10, 2, 0, 0, 20, tzinfo=UTC)
RANGE = (0.0, 100.0)
NAN, INF = float("nan"), float("inf")


@pytest.fixture
def check():
    return StaticCheck(StaticCheckSettings())


def feature_row(delta: float, neighbors: float = 5.0, has_range: float = 1.0):
    """The three features spoofed_data reads, as PreProcess writes them."""
    return {
        "has_range": has_range,
        "neighbor_count": neighbors,
        "spatial_delta_mean": delta,
    }


# --- out_of_range ---------------------------------------------------------------


@pytest.mark.parametrize("value", [100.01, -0.01])
def test_out_of_range_flags_a_value_past_either_bound(check, value):
    readings = [make_reading(value=50.0, second=0), make_reading(value=value, second=1)]
    assert check.out_of_range(readings, RANGE)


def test_out_of_range_accepts_values_on_the_bounds(check):
    readings = [make_reading(value=0.0, second=0), make_reading(value=100.0, second=1)]
    assert not check.out_of_range(readings, RANGE)


def test_out_of_range_is_skipped_without_a_range(check):
    assert not check.out_of_range([make_reading(value=1e9)], None)


@pytest.mark.parametrize("readings", [[], [make_reading(value=NAN)]])
def test_out_of_range_is_false_with_nothing_to_judge(check, readings):
    assert not check.out_of_range(readings, RANGE)


def test_out_of_range_ignores_non_finite_values(check):
    assert not check.out_of_range([make_reading(value=INF)], RANGE)


# --- sensor_is_down -------------------------------------------------------------


@pytest.mark.parametrize(
    "readings",
    [[], [make_reading(value=NAN, second=19)], [make_reading(value=INF, second=19)]],
)
def test_sensor_is_down_without_a_finite_reading(check, readings):
    assert check.sensor_is_down(readings, WINDOW_END)


def test_sensor_is_down_when_the_newest_reading_is_too_old(check):
    readings = [make_reading(second=3), make_reading(second=9)]  # 11 s of silence
    assert check.sensor_is_down(readings, WINDOW_END)


def test_sensor_is_up_at_exactly_the_allowed_silence(check):
    assert not check.sensor_is_down([make_reading(second=10)], WINDOW_END)


def test_sensor_is_up_with_a_recent_reading(check):
    readings = [make_reading(second=2), make_reading(second=18)]
    assert not check.sensor_is_down(readings, WINDOW_END)


def test_sensor_is_down_when_only_a_nan_is_recent(check):
    readings = [make_reading(second=3), make_reading(value=NAN, second=19)]
    assert check.sensor_is_down(readings, WINDOW_END)


def test_sensor_is_down_reads_a_naive_window_end_as_utc(check):
    naive_end = WINDOW_END.replace(tzinfo=None)
    assert not check.sensor_is_down([make_reading(second=18)], naive_end)
    assert check.sensor_is_down([make_reading(second=3)], naive_end)


# --- spoofed_data ---------------------------------------------------------------


@pytest.mark.parametrize("delta", [0.3, -0.3])
def test_spoofed_data_flags_a_mean_far_from_the_neighbours(check, delta):
    assert check.spoofed_data(feature_row(delta))


def test_spoofed_data_accepts_a_small_delta(check):
    assert not check.spoofed_data(feature_row(0.2))  # the threshold itself is fine


def test_spoofed_data_is_skipped_without_a_range(check):
    assert not check.spoofed_data(feature_row(0.9, has_range=0.0))


def test_spoofed_data_is_skipped_with_too_few_neighbours(check):
    assert not check.spoofed_data(feature_row(0.9, neighbors=2.0))
    assert check.spoofed_data(feature_row(0.9, neighbors=3.0))


@pytest.mark.parametrize("features", [{}, feature_row(NAN)])
def test_spoofed_data_never_raises_on_a_bad_row(check, features):
    assert not check.spoofed_data(features)


def test_thresholds_come_from_the_settings():
    strict = StaticCheck(StaticCheckSettings(spoof_delta=0.05, down_after_seconds=1.0))
    assert strict.spoofed_data(feature_row(0.1))
    assert strict.sensor_is_down([make_reading(second=18)], WINDOW_END)
