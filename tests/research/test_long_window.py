"""The long-window model's tables and scoring, moved out of the notebook (#134)."""

import json
from collections.abc import Callable

import numpy as np
import pytest

from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.long_preprocess import LongPreProcess
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import get_dataset_settings
from guardian_layer.utils.schema import Sensor
from research.shared import long_window
from research.shared.cache import load_pickle
from research.shared.long_scoring import budget_threshold
from research.shared.long_window import (
    long_and_base,
    long_columns,
    long_decoupling,
    long_extra,
    long_extra_methods,
    long_keys,
    long_kinds,
    long_table_path,
    reuse_keys,
    wide_long_columns,
    wide_long_window,
)
from research.shared.paths import cache_root, research_root
from research.shared.settings import get_research_settings
from research.shared.short_window import generator_readings

baseline = json.loads(
    (research_root() / "tests/research/fixtures/baseline_134.json").read_text(
        encoding="utf-8"
    )
)
constants = baseline["constants"]


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("LONG_KEYS", long_keys),
        ("LONG_KINDS", long_kinds),
        ("REUSE_KEYS", reuse_keys),
        ("LONG_COLUMNS", long_columns),
        ("LONG_EXTRA_METHODS", long_extra_methods),
        ("LONG_EXTRA", long_extra),
        ("WIDE_LONG_COLUMNS", wide_long_columns),
    ],
)
def test_derived_names_match_snapshot(
    name: str,
    value: Callable[[], tuple[str, ...]],
    assert_same_ordered: Callable[[object, object], None],
) -> None:
    assert_same_ordered(value(), constants[name])


def test_long_cache_names_match_snapshot(
    assert_same_ordered: Callable[[object, object], None],
) -> None:
    sources = get_research_settings().long_window.long_sources
    names = {
        f"{window}|{seed}|{wide}": long_table_path(
            window, seed, sources, wide=wide
        ).name
        for window in (86400.0,)
        for seed in (0, 1, 2)
        for wide in (False, True)
    }
    assert_same_ordered(names, baseline["long_cache_names"])


def test_the_parquet_settings_keep_the_long_cache_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the copy's part size does not change its readings (#158): no cache key
    sources = get_research_settings().long_window.long_sources
    before = long_table_path(86400.0, 0, sources).name
    settings = get_dataset_settings()
    parquet = settings.parquet.model_copy(update={"chunk_rows": 1000})
    pointed = settings.model_copy(update={"parquet": parquet})
    # a stand-in for the settings getter: a lambda is the shortest zero-arg callable
    monkeypatch.setattr(long_window, "get_dataset_settings", lambda: pointed)
    assert long_table_path(86400.0, 0, sources).name == before


@pytest.mark.skipif(
    not (cache_root() / "long_tables" / "24h_seed0_dad043881295.pkl").exists(),
    reason="needs the cached 24 h long table of seed 0",
)
def test_real_long_table_loads() -> None:
    path = cache_root() / "long_tables" / "24h_seed0_dad043881295.pkl"
    fields = load_pickle(path)
    assert isinstance(fields, dict) and "features" in fields


def test_budget_threshold_keeps_clean_false_alarms_within_budget() -> None:
    # instant: the budget threshold keeps clean false alarms within budget and picks
    # the best F1 above that
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.4, 0.8, 0.95])
    truth = np.array([0, 0, 0, 0, 1, 1, 1])
    # 4 clean 1-day windows allow 0.16 false alarms: none, so the threshold is >= 0.9
    threshold = budget_threshold(scores, truth, 86400.0)
    assert threshold >= 0.9 and (scores[truth == 0] > threshold).sum() == 0
    assert (scores[truth > 0] > threshold).sum() == 1  # only 0.95 stays above
    # 100 clean days allow 4: the 0.9 clean score may then be flagged
    threshold = budget_threshold(scores, truth, 100 * 86400.0)
    assert threshold < 0.4  # every anomaly caught, 1 of 4 allowed false alarms used


def test_wide_builder_decouples_the_grid_long_features_does() -> None:
    # the wide builder keeps the shipped rows and its native method equals the
    # shipped lw_ columns; 6 h: a 24 h run is slow
    preprocess = get_settings().preprocess
    long_preprocess = LongPreProcess(
        PreProcess(), Decompose(), get_settings().long_window
    )
    window = [r.sensor for r in generator_readings(0, 6 * 3600)]
    shipped = long_and_base(long_preprocess, PreProcess(), Decompose(), "none", window)
    wide = wide_long_window(long_preprocess, PreProcess(), Decompose(), "none", window)
    by_sensor: dict[str, list[Sensor]] = {}
    for reading in long_preprocess.unique_readings(
        long_preprocess.preprocessor.finite(window)
    ):
        by_sensor.setdefault(reading.sensor_id, []).append(reading)
    native_keys = tuple(
        f"lw_{key}" for key in preprocess.method_keys[preprocess.native_method]
    )
    assert shipped, "no sensor in the 6 h window"
    for sensor_id, row in shipped.items():
        assert all(wide[sensor_id][key] == row[key] for key in row)
        assert set(long_extra()) <= set(wide[sensor_id])
        native = long_decoupling(
            long_preprocess, by_sensor[sensor_id], (preprocess.native_method,)
        )
        assert all(np.isclose(native[key], row[key]) for key in native_keys), sensor_id


def other_data_key(names: tuple[str, ...], settings: object) -> dict[str, str]:
    """A data_key stand-in for a new export of every source."""
    return {name: "exported again" for name in names}


def test_long_cache_key_follows_the_data(monkeypatch: pytest.MonkeyPatch) -> None:
    # a new export names another table (#158)
    sources = get_research_settings().long_window.long_sources
    before = long_table_path(86400.0, 0, sources)
    monkeypatch.setattr(long_window, "data_key", other_data_key)
    assert long_table_path(86400.0, 0, sources) != before
