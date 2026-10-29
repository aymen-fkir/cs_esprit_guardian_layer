import numpy as np
import pytest

from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import LongPreProcess
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import LongWindowSettings, get_settings

LONG_KEYS = get_settings().preprocess.long_keys
NEIGHBOUR_KEYS = {"lw_neighbour_slope_delta", "lw_neighbor_count"}
SIX_HOURS = np.arange(0.0, 6 * 3600, 60.0)  # one reading a minute


@pytest.fixture
def long_preprocess() -> LongPreProcess:
    return LongPreProcess(PreProcess(), Decompose(), LongWindowSettings())


def noise(size: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 1.0, size)


def test_grid_averages_each_bucket(long_preprocess):
    times = np.arange(0.0, 600.0, 60.0)  # 10 readings, two 300 s buckets
    _, grid, filled = long_preprocess.time_grid(times, np.arange(10.0))
    assert filled == 2
    assert grid.tolist() == [2.0, 7.0]


def test_a_gap_is_interpolated_but_not_counted(long_preprocess):
    times = np.array([0.0, 60.0, 960.0, 1020.0])  # buckets 0 and 3 filled
    _, grid, filled = long_preprocess.time_grid(times, np.array([0.0, 0.0, 3.0, 3.0]))
    assert filled == 2
    assert grid.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_hourly_sensor_is_not_interpolated(long_preprocess):
    times = np.arange(6) * 3600.0
    _, grid, filled = long_preprocess.time_grid(times, np.arange(6.0))
    assert filled == 6
    assert len(grid) == 6


def test_an_old_timestamp_does_not_stretch_the_grid(long_preprocess):
    ten_years = 10 * 365 * 86400.0
    times = np.concatenate(([-ten_years], np.arange(0.0, 86400.0, 300.0)))
    _, grid, _ = long_preprocess.time_grid(times, np.ones(len(times)))
    assert len(grid) <= 86400 / 300 + 1


def test_ramp_has_a_high_trend_scatter_ratio(long_preprocess):
    ramp = np.linspace(0.0, 10.0, len(SIX_HOURS)) + 0.1 * noise(len(SIX_HOURS))
    ramp_row, _ = long_preprocess.long_features(SIX_HOURS, ramp)
    noise_row, _ = long_preprocess.long_features(SIX_HOURS, noise(len(SIX_HOURS)))
    assert ramp_row["lw_trend_scatter_ratio"] > 5 * noise_row["lw_trend_scatter_ratio"]


def test_frozen_tail_gives_a_long_flat_run(long_preprocess):
    half = len(SIX_HOURS) // 2
    # 0.1 is not exact in binary: bucket means of 0.1 differ in the last bit
    values = np.concatenate((noise(half), np.full(len(SIX_HOURS) - half, 0.1)))
    row, _ = long_preprocess.long_features(SIX_HOURS, values)
    assert row["lw_flat_run_share"] >= 0.5


def test_flat_series_has_no_nan(long_preprocess):
    row, slope = long_preprocess.long_features(SIX_HOURS, np.full(len(SIX_HOURS), 3.0))
    assert slope == 0.0
    assert row["lw_trend_scatter_ratio"] == 0.0
    assert row["lw_flat_run_share"] == 1.0
    assert all(np.isfinite(list(row.values())))


def test_a_perfect_ramp_is_capped(long_preprocess):
    ramp = np.linspace(0.0, 10.0, len(SIX_HOURS))
    row, slope = long_preprocess.long_features(SIX_HOURS, ramp)
    assert slope > 0
    assert 0 < row["lw_trend_scatter_ratio"] <= PreProcess().settings.ratio_cap


def test_one_reading_gives_zeros(long_preprocess):
    row, slope = long_preprocess.long_features(np.array([0.0]), np.array([5.0]))
    assert row["lw_grid_points"] == 1.0
    assert slope == 0.0
    assert all(value == 0.0 for key, value in row.items() if key != "lw_grid_points")


def test_readings_at_one_timestamp_give_zeros(long_preprocess):
    row, _ = long_preprocess.long_features(np.zeros(5), np.arange(5.0))
    assert row["lw_grid_points"] == 1.0
    assert all(np.isfinite(list(row.values())))


def test_a_change_at_the_window_start_changes_the_features(long_preprocess):
    # the 20 s path keeps only the end of a window; the long features see all of it
    values = noise(len(SIX_HOURS))
    shifted = values.copy()
    shifted[:60] += 5.0  # the first hour only
    first, _ = long_preprocess.long_features(SIX_HOURS, values)
    second, _ = long_preprocess.long_features(SIX_HOURS, shifted)
    assert first != second


def test_long_features_writes_the_long_keys_minus_neighbours(long_preprocess):
    row, _ = long_preprocess.long_features(SIX_HOURS, noise(len(SIX_HOURS)))
    assert tuple(row) == tuple(key for key in LONG_KEYS if key not in NEIGHBOUR_KEYS)
