"""The short-window model's tables: what trains, what validates, when they are rebuilt
(#186)."""

import numpy as np
import pytest

from guardian_layer.utils.dataset_config import ScreeningSettings, get_dataset_settings
from guardian_layer.utils.schema import WindowDataset
from research.shared import short_window
from research.shared.settings import get_research_settings

WINDOWS = 10


def part(name: str, sensor: str = "1") -> WindowDataset:
    """One clean sensor's windows: 7 train, the last 2 of them validate."""
    number, nothing = np.arange(WINDOWS), np.zeros(WINDOWS, dtype=bool)
    return WindowDataset(
        features=np.zeros((WINDOWS, 1)),
        label=nothing,
        kind=np.full(WINDOWS, ""),
        sensor_type=np.full(WINDOWS, "temperature"),
        real_fault=nothing,
        event=nothing,
        source_label=np.full(WINDOWS, ""),
        train=number < 7,
        late=(number >= 5) & (number < 7),
        out_of_range=nothing,
        sensor_id=np.full(WINDOWS, f"{name}:{sensor}:temperature"),
        window=number,
        dataset=np.full(WINDOWS, name),
        spreads={},
    )


@pytest.fixture
def tables(monkeypatch):
    monkeypatch.setattr(
        short_window, "grid_parts", lambda name, *_: [part(name), part(name)]
    )
    monkeypatch.setattr(
        short_window,
        "generator_part",
        lambda seed, *_: part("generator", f"run{seed}"),
    )
    return short_window.short_tables(injection_seed=0)


def test_whole_generator_runs_validate_the_last_ones(tables):
    seeds = get_research_settings().short_window.generator_train_seeds
    share = get_dataset_settings().injection.validation_share
    held = seeds[-round(share * len(seeds)) :]
    late = np.unique(tables.train.sensor_id[tables.train.late]).tolist()
    runs = [name for name in late if name.startswith("generator")]
    assert runs == [f"generator:run{seed}:temperature" for seed in held]
    generated = tables.train.dataset == "generator"
    assert (tables.train.late & generated).sum() == len(held) * WINDOWS


def test_a_grid_source_still_validates_on_its_last_training_windows(tables):
    for name in get_research_settings().short_window.short_sources:
        own = tables.train.dataset == name
        assert np.flatnonzero(tables.train.late[own]).tolist() == [5, 6]


def test_a_changed_screening_limit_rebuilds_the_tables(monkeypatch):
    monkeypatch.setattr(short_window, "data_key", lambda *_: {})  # needs the datasets
    before = short_window.short_key(None, None)
    changed = get_dataset_settings().model_copy(
        update={"screening": ScreeningSettings(gap_slots=7)}
    )
    monkeypatch.setattr(short_window, "get_dataset_settings", lambda: changed)
    assert short_window.short_key(None, None) != before
