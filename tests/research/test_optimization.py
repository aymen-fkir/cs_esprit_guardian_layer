"""Optimization helpers moved out of the notebook (#134)."""

import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from guardian_layer.ai.datasets.windows import process_window
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.schema import Anomalies, Sensor
from mocks.data_generator.telemetry_generator import generate
from research.shared.optimization import (
    best_threshold,
    class_index,
    decoupling_keys,
    default_spoof_classes,
    fit,
    late_windows,
    optimize_variants,
    ratio,
    slope,
    table_keys,
    type_codes,
    unit_power,
    window_table,
)
from research.shared.paths import research_root

constants = json.loads(
    (research_root() / "tests/research/fixtures/baseline_134.json").read_text(
        encoding="utf-8"
    )
)["constants"]


def as_json(value: object) -> object:
    """Tuples become lists and enums strings, as in the fixture."""
    return json.loads(json.dumps(value))


@dataclass
class FakeData:
    kind: npt.NDArray[np.str_]
    dataset: npt.NDArray[np.str_]
    window: npt.NDArray[np.int64]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("DECOUPLING_KEYS", decoupling_keys),
        ("TABLE_KEYS", table_keys),
        ("UNIT_POWER", unit_power),
        ("TYPE_CODES", type_codes),
        ("OPTIMIZE_VARIANTS", optimize_variants),
        ("SPOOF_CLASSES", default_spoof_classes),
    ],
)
def test_derived_names_match_snapshot(name: str, value: Callable[[], Any]) -> None:
    assert as_json(value()) == constants[name]


def test_window_table_columns_are_the_production_ones() -> None:
    # generator data: ranges, no range, no location, no metadata
    window = [
        Sensor.model_validate(message)
        for message in generate(seed=0, sensors=20, duration=20)[0]
    ]
    production = process_window(PreProcess(), Decompose(), "none", window)
    table = window_table(PreProcess(), Decompose(), "none", window)
    keys = PreProcess().feature_keys("none")  # rows also carry the short-window keys
    assert all(table[s][k] == production[s][k] for s in production for k in keys)
    assert all(set(table[s]) == set(table_keys()) for s in table)


def test_slope_and_ratio() -> None:
    times = np.array([0.0, 1.0, 2.0])
    assert slope(times, np.array([1.0, 3.0, 5.0])) == pytest.approx(2.0)
    assert slope(np.array([1.0, 1.0]), np.array([1.0, 2.0])) == 0.0
    assert ratio(np.array([0.99]), np.array([0.99]))[0] == 0.0


def test_best_threshold_separates_the_classes() -> None:
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    truth = np.array([0, 0, 1, 1])
    assert 0.2 < best_threshold(scores, truth) <= 0.8


def test_class_index_counts_spoof_only_as_a_class() -> None:
    data: Any = FakeData(
        np.array(["", "stuck", "spoof"]), np.array(["a"]), np.array([0])
    )
    classes = (Anomalies.SENSOR_MALFUNCTION, Anomalies.NOT_SENSOR_DATA)
    spoofed = (*classes, Anomalies.SPOOFED_DATA)
    assert class_index(data, classes)[2] == 0
    assert class_index(data, spoofed)[2] == 3


def test_late_windows_takes_the_last_share() -> None:
    data: Any = FakeData(np.array([""] * 10), np.array(["a"] * 10), np.arange(10))
    late = late_windows(data, np.ones(10, dtype=bool))
    assert late.tolist() == [False] * 8 + [True] * 2


def test_fit_default_and_bigger_params() -> None:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(60, 3))
    truth = rng.integers(0, 3, 60)
    keys = ("a", "b", "c")
    assert fit(features, truth, keys).keys == keys
    assert fit(features, truth, keys, n_estimators=5, max_depth=2).keys == keys


def test_no_import_cycle() -> None:
    root = research_root()
    names = sorted(p.stem for p in (root / "research/shared").glob("*.py"))
    for name in names:
        module = "research.shared" if name == "__init__" else f"research.shared.{name}"
        done = subprocess.run(
            [sys.executable, "-c", f"import {module}"],
            cwd=root,
            env={**os.environ, "PYTHONPATH": str(root)},
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, f"{module}: {done.stderr[-500:]}"


def test_optimization_does_not_import_models() -> None:
    source = (
        root_file := research_root() / "research/shared/optimization.py"
    ).read_text(encoding="utf-8")
    assert root_file.exists()
    assert "research.shared.models" not in source
