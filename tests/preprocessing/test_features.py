import numpy as np
import pytest
from message_factory import make_message

from guardian_layer.preprocessing.features import (
    VALUE_KEYS,
    find_range,
    normalize,
    resample,
    sensor_series,
    value_features,
)


def test_series_is_sorted_by_time():
    late, early = make_message(second=5, value=2.0), make_message(second=1, value=1.0)
    times, values = sensor_series([late, early])
    assert times[1] - times[0] == 4
    assert values.tolist() == [1.0, 2.0]


def test_own_range_wins():
    own = make_message(lower_range=0.0, upper_range=10.0)
    peer = make_message("water_level-02", lower_range=0.0, upper_range=500.0)
    assert find_range([own], [own, peer]) == (0.0, 10.0)


def test_range_falls_back_to_the_cluster_then_to_none():
    no_range = make_message(lower_range=None, upper_range=None)
    peer = make_message("water_level-02", lower_range=0.0, upper_range=500.0)
    assert find_range([no_range], [no_range, peer]) == (0.0, 500.0)
    assert find_range([no_range], [no_range]) is None


def test_range_scaling_maps_the_range_to_zero_one():
    values = np.array([0.0, 50.0, 100.0, 150.0])
    assert normalize(values, (0.0, 100.0)).tolist() == [0.0, 0.5, 1.0, 1.5]


def test_without_range_values_are_z_scored():
    scaled = normalize(np.array([1.0, 2.0, 3.0]), None)
    assert scaled.mean() == pytest.approx(0.0)
    assert scaled.std() == pytest.approx(1.0)
    assert normalize(np.array([4.0, 4.0]), None).tolist() == [0.0, 0.0]


def test_resample_fills_gaps_on_a_one_second_grid():
    resampled = resample(np.array([0.0, 3.0]), np.array([0.0, 3.0]))
    assert resampled.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_resample_grid_is_bounded_by_an_old_timestamp():
    resampled = resample(np.array([0.0, 31_536_000.0]), np.array([0.0, 1.0]))
    assert len(resampled) <= 21


def test_stuck_series_is_flat():
    times = np.arange(6, dtype=float)
    features = value_features(times, np.full(6, 0.4), has_range=True)
    assert features["flatline_ratio"] == 1.0
    assert features["rate_of_change_max_abs"] == 0.0
    assert features["has_range"] == 1.0


def test_jump_gives_a_high_rate_of_change():
    times = np.arange(6, dtype=float)
    values = np.array([0.4, 0.4, 0.4, 0.9, 0.4, 0.4])
    features = value_features(times, values, has_range=True)
    assert features["rate_of_change_max_abs"] == pytest.approx(0.5)
    assert features["rolling_variance_max"] > 0


def test_features_always_have_the_same_keys():
    empty = value_features(np.array([]), np.array([]), has_range=False)
    single = value_features(np.array([0.0]), np.array([0.5]), has_range=False)
    assert tuple(empty) == tuple(single) == VALUE_KEYS
    assert single["sample_count"] == 1.0
    assert single["rate_of_change_mean_abs"] == 0.0


def test_constant_values_without_range_normalize_to_zero_despite_rounding():
    for value in (0.1, 0.7, 3.3, 12.34):
        for count in (3, 6):
            assert normalize(np.full(count, value), None).tolist() == [0.0] * count
