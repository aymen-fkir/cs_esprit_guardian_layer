"""The faster research builds give the cached tables bit for bit (#134).

Each test rebuilds a table the real cache already holds into a scratch cache root and
compares it field by field. The real cache is only read: the readings files the build
needs are linked (else copied) into ``tmp_path``, and ``GUARDIAN_DATA_DIR`` points
there. Every test skips when the real files are missing.
"""

import dataclasses
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

from guardian_layer.models.dataset import WindowDataset
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import get_dataset_settings
from research.shared.cache import load_pickle
from research.shared.data import read_key
from research.shared.long_window import long_table, long_table_path
from research.shared.parallel import reset_chunk_pool
from research.shared.paths import cache_root
from research.shared.settings import get_research_settings
from research.shared.short_scoring import short_fit
from research.shared.short_window import (
    ShortTables,
    base_keys,
    cached_short_tables,
    select,
    short_train,
    table_cache_path,
)

pytestmark = pytest.mark.slow


def short_reading_names() -> list[str]:
    """The readings files the short build reads (its generator runs need none)."""
    return list(get_research_settings().short_window.short_sources)


def long_reading_names() -> list[str]:
    """The readings files the long build reads: a source read another way for the
    long windows (Array of Things) has its own ``.long`` file."""
    dataset_settings = get_dataset_settings()
    settings = dataset_settings.long_window(
        get_settings().long_window.window_seconds[0]
    )
    return [
        f"{name}.long"
        if read_key(name, settings) != read_key(name, dataset_settings)
        else name
        for name in get_research_settings().long_window.long_sources
    ]


def missing_readings(names: list[str]) -> list[str]:
    """The names with no readings file in the real cache."""
    return [n for n in names if not (cache_root() / "readings" / f"{n}.npz").exists()]


def smallest_long_table() -> tuple[Path, int, bool] | None:
    """The smallest cached 24 h long table: its path, injection seed and wide flag;
    None when no such table is cached."""
    sources = get_research_settings().long_window.long_sources
    found = [
        (long_table_path(86400.0, seed, sources, wide=wide).stat().st_size, seed, wide)
        for seed in get_research_settings().common.injection_seeds
        for wide in (False, True)
        if long_table_path(86400.0, seed, sources, wide=wide).exists()
    ]
    if not found:
        return None
    _, seed, wide = min(found)
    return long_table_path(86400.0, seed, sources, wide=wide), seed, wide


def stage_readings(names: list[str], root: Path) -> None:
    """Give ``root`` the real cache's readings files ``names`` and nothing else:
    hard-linked (nothing here writes them), copied when a link is not possible."""
    target = root / "readings"
    target.mkdir(parents=True)
    for name in names:
        source = cache_root() / "readings" / f"{name}.npz"
        try:
            os.link(source, target / source.name)
        except OSError:
            shutil.copy2(source, target / source.name)


def differing_fields(old: WindowDataset, new: WindowDataset) -> list[str]:
    """The WindowDataset fields that are not equal (arrays: np.array_equal)."""
    names = [field.name for field in dataclasses.fields(WindowDataset)]
    return [
        name
        for name in names
        if not np.array_equal(getattr(old, name), getattr(new, name))
    ]


@pytest.fixture(scope="module")
def short_pair(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[ShortTables, ShortTables]]:
    """The cached seed-0 short tables (clean=None) and the ones rebuilt from scratch
    (cached, rebuilt)."""
    real_path = table_cache_path(0)
    missing = missing_readings(short_reading_names())
    if not real_path.exists() or missing:
        pytest.skip(f"needs {real_path.name} and the readings {missing}")
    cached = ShortTables(**load_pickle(real_path))  # pyright: ignore[reportArgumentType, reportCallIssue]
    root = tmp_path_factory.mktemp("short_cache")
    stage_readings(short_reading_names(), root)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GUARDIAN_DATA_DIR", str(root))
        assert not table_cache_path(0).exists()  # absent here: it gets built
        rebuilt = cached_short_tables(0)
    # yielded outside the patch: the module's other tests read the real cache
    yield cached, rebuilt
    reset_chunk_pool()


def test_short_table_rebuild_matches_cache(
    short_pair: tuple[ShortTables, ShortTables],
) -> None:
    cached, rebuilt = short_pair
    differing = {
        part.name: differing_fields(
            getattr(cached, part.name), getattr(rebuilt, part.name)
        )
        for part in dataclasses.fields(ShortTables)
    }
    assert differing == {"train": [], "generator": [], "whole_second": []}


def test_short_fit_unchanged(short_pair: tuple[ShortTables, ShortTables]) -> None:
    cached, rebuilt = short_pair
    old_data = select(cached.train, base_keys())
    new_data = select(rebuilt.train, base_keys())
    old_model, _, _ = short_fit(old_data, short_train(old_data))
    new_model, _, _ = short_fit(new_data, short_train(new_data))
    # the same rows through both models
    old = old_model.classifier.predict_proba(old_data.features)
    new = new_model.classifier.predict_proba(old_data.features)
    assert np.array_equal(old, new)


def test_long_table_rebuild_matches_cache(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    picked = smallest_long_table()
    missing = missing_readings(long_reading_names())
    if picked is None or missing:
        pytest.skip(f"needs a cached 24 h long table and the readings {missing}")
    real_path, seed, wide = picked
    root = tmp_path_factory.mktemp("long_cache")
    stage_readings(long_reading_names(), root)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("GUARDIAN_DATA_DIR", str(root))
        assert not long_table_path(
            86400.0, seed, get_research_settings().long_window.long_sources, wide=wide
        ).exists()
        rebuilt = long_table(86400.0, seed, wide=wide)
    reset_chunk_pool()
    # loaded after the rebuild: the cached table (about 5 GB) is not held during it
    cached = WindowDataset(**load_pickle(real_path))  # pyright: ignore[reportArgumentType, reportCallIssue]
    assert differing_fields(cached, rebuilt) == []
