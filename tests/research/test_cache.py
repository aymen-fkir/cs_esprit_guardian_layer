"""Pickled research caches (#134)."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from guardian_layer.utils.schema import WindowDataset
from research.shared.cache import load_pickle, save_pickle
from research.shared.short_window import ShortTables


def tiny_dataset() -> WindowDataset:
    """A one-row WindowDataset: enough to pickle."""
    flags = np.zeros(1, dtype=bool)
    names = np.array(["a"])
    return WindowDataset(
        features=np.zeros((1, 1)),
        label=flags,
        kind=names,
        sensor_type=names,
        real_fault=flags,
        event=flags,
        source_label=names,
        train=flags,
        out_of_range=flags,
        sensor_id=names,
        window=np.zeros(1, dtype=np.int64),
        dataset=names,
        spreads={},
    )


def test_load_pickle_maps_main_to_shared(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    data = tiny_dataset()
    tables = ShortTables(train=data, generator=data, whole_second=data)
    # pickled as the notebook did: the class found as __main__.ShortTables
    monkeypatch.setattr(ShortTables, "__module__", "__main__")
    monkeypatch.setattr(sys.modules["__main__"], "ShortTables", ShortTables, False)
    blob = pickle.dumps(tables)
    monkeypatch.undo()
    assert b"__main__" in blob
    path = tmp_path / "tables.pkl"
    path.write_bytes(blob)

    loaded = load_pickle(path)

    assert type(loaded) is ShortTables
    assert type(loaded).__module__ == "research.shared.short_window"


def test_save_pickle_round_trips_and_leaves_no_part_file(tmp_path: Path) -> None:
    path = tmp_path / "parts.pkl"
    save_pickle({"train": tiny_dataset()}, path)
    loaded = load_pickle(path)
    assert isinstance(loaded, dict)
    assert np.array_equal(loaded["train"].features, np.zeros((1, 1)))
    assert [p.name for p in tmp_path.iterdir()] == ["parts.pkl"]
