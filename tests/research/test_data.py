"""The data helpers moved out of the notebook (#134)."""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from guardian_layer.utils.dataset_config import get_dataset_settings
from research.shared.data import (
    get_readings_cache,
    read_key,
    reset_readings_cache,
    train_kinds,
)
from research.shared.paths import cache_root, research_root

baseline = json.loads(
    (research_root() / "tests/research/fixtures/baseline_134.json").read_text(
        encoding="utf-8"
    )
)


@pytest.mark.parametrize("name", list(baseline["read_keys"]))
def test_read_key_matches_snapshot(
    name: str, assert_same_ordered: Callable[[object, object], None]
) -> None:
    assert_same_ordered(
        read_key(name, get_dataset_settings()), baseline["read_keys"][name]
    )


def test_cache_root_honours_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GUARDIAN_DATA_DIR", str(tmp_path))
    assert cache_root() == tmp_path
    monkeypatch.delenv("GUARDIAN_DATA_DIR")
    assert cache_root() == Path.home() / ".cache" / "guardian_layer"


def test_research_root_holds_pyproject() -> None:
    assert (research_root() / "pyproject.toml").exists()


def test_long_settings_change_only_the_sampled_read_key() -> None:
    # the long settings change the read key of the sampled source only, so the
    # unsampled sources reuse their files
    settings = get_dataset_settings()
    long = settings.long_window(21600.0)
    assert read_key("bellinge", long) == read_key("bellinge", settings)
    assert read_key("array_of_things", long) != read_key("array_of_things", settings)
    assert "block_hours" not in read_key("bellinge", settings)


def test_readings_cache_is_one_object_until_reset() -> None:
    first = get_readings_cache()
    assert get_readings_cache() is first
    reset_readings_cache()
    assert get_readings_cache() is not first


def test_train_kinds_are_fault_then_fabricated_kinds() -> None:
    injection = get_dataset_settings().injection
    assert train_kinds() == (*injection.fault_kinds, *injection.fabricated_kinds)


def test_train_kinds_match_snapshot() -> None:
    assert list(train_kinds()) == baseline["constants"]["TRAIN_KINDS"]
