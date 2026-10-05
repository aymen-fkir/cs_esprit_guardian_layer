import sys
from pathlib import Path

import numpy as np
import pytest

# research/ isn't an installed package; put the repo root on sys.path to import it
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.common import outside_range, within_window_spreads  # noqa: E402
from research.intel_lab import Readings  # noqa: E402


def make_readings():
    # rows 0-3 / 4-7 / 8-11 / 12-14: four sensor-windows
    values = {
        "temperature": np.array(
            [0.0, 2.0, 0.0, 2.0] + [0.0, 6.0, 0.0, 6.0] + [5.0] * 4 + [1.0, 9.0, 1.0],
        ),
        "humidity": np.array([40.0] * 15),  # flat everywhere
        "light": np.array([0.0] * 8 + [10.0, 30.0, 10.0, 30.0] + [0.0, 50.0, 0.0]),
    }
    n = 15
    return Readings(
        slot=np.arange(n, dtype=np.int64),
        epoch=np.arange(n, dtype=np.int64),
        mote=np.ones(n, dtype=np.int64),
        values=values,
        voltage=np.full(n, 2.6),
    )


def groups(*sizes):
    rows = np.arange(sum(sizes))
    return dict(enumerate(np.split(rows, np.cumsum(sizes)[:-1])))


def test_spread_is_the_median_of_the_non_zero_window_stds():
    readings = make_readings()
    spreads = within_window_spreads(readings, groups(4, 4, 4, 3), [0, 1, 2, 3])
    # temperature stds: 1, 3, 0 (flat, ignored), 3.27 (3 readings, too few: ignored)
    assert spreads["temperature"] == pytest.approx(2.0)  # median of 1 and 3
    # light stds: 0 (flat), 0, 10, ignored
    assert spreads["light"] == pytest.approx(10.0)
    assert spreads["humidity"] == 0.0  # no window varies at all


def test_only_the_given_keys_are_used():
    readings = make_readings()
    spreads = within_window_spreads(readings, groups(4, 4, 4, 3), [1])
    assert spreads["temperature"] == pytest.approx(3.0)


def test_out_of_range_flags_values_outside_the_type_range():
    values = {
        "temperature": np.array([20.0, 51.0, 20.0, -0.1]),
        "humidity": np.array([40.0, 40.0, 101.0, 40.0]),
        "light": np.array([5.0, 5.0, 5.0, 5.0]),
    }
    assert outside_range("temperature", values, np.array([0, 2])) is False
    assert outside_range("temperature", values, np.array([0, 1])) is True
    assert outside_range("temperature", values, np.array([2, 3])) is True
    assert outside_range("humidity", values, np.array([1, 2])) is True
    assert outside_range("light", values, np.array([0, 1, 2, 3])) is False
