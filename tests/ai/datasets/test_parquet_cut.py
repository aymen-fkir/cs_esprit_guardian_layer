import functools
from pathlib import Path

import pytest

from guardian_layer.ai.datasets.parquet.cut import cut_copy
from guardian_layer.ai.datasets.parquet.exceptions import ParquetSettingsMismatch
from guardian_layer.ai.datasets.parquet.export import ParquetExporter
from guardian_layer.ai.datasets.parquet.manifest import read_manifest
from guardian_layer.ai.datasets.parquet.reader import ParquetReadings
from guardian_layer.utils.dataset_config import (
    DatasetSettings,
    InjectionSettings,
    LongInjectionSettings,
)

SETTINGS = DatasetSettings(
    injection=InjectionSettings(
        sample_seconds={"src": 1800.0, "other": 1800.0},
        sample_every_hours={"src": 29},
        block_hours=2,
    ),
    long_injection=LongInjectionSettings(
        sample_every_hours={"src": 31}, block_hours=24
    ),
)


def given_load(readings, name: str, settings: DatasetSettings):
    return readings


@pytest.fixture
def copies(tmp_path, make_readings) -> tuple[Path, Path]:
    """A full copy of ``src`` and ``other`` (five days each), and its shared cut."""
    full, shared = tmp_path / "full", tmp_path / "shared"
    load = functools.partial(given_load, make_readings(slots=240, period=1800.0))
    ParquetExporter(SETTINGS, load=load).export(["src", "other"], full)
    cut_copy(full, shared, SETTINGS)
    return full, shared


def test_the_shared_copy_reads_like_the_full_one_under_both_pairs(
    copies, same, with_root
):
    full, shared = copies
    for settings in (SETTINGS, SETTINGS.long_window(86400.0)):
        same(
            ParquetReadings(with_root(settings, shared)).raw("src"),
            ParquetReadings(with_root(settings, full)).raw("src"),
        )


def test_the_shared_copy_is_smaller_and_records_its_pairs(copies):
    full, shared = (read_manifest(folder) for folder in copies)
    assert shared.sources["src"].cuts == [(29, 2), (31, 24)]
    assert 0 < shared.sources["src"].rows < full.sources["src"].rows
    assert shared.sources["src"].loader == full.sources["src"].loader


def test_an_uncut_source_is_copied_whole(copies, same, with_root):
    full, shared = copies
    assert (
        read_manifest(shared).sources["other"] == read_manifest(full).sources["other"]
    )
    same(
        ParquetReadings(with_root(SETTINGS, shared)).raw("other"),
        ParquetReadings(with_root(SETTINGS, full)).raw("other"),
    )


def with_pair(every: int, block: int) -> DatasetSettings:
    injection = SETTINGS.injection.model_copy(
        update={"sample_every_hours": {"src": every}, "block_hours": block}
    )
    return SETTINGS.model_copy(update={"injection": injection})


def test_reading_the_shared_copy_with_another_pair_raises(copies, with_root):
    _, shared = copies
    with pytest.raises(ParquetSettingsMismatch, match="src"):
        ParquetReadings(with_root(with_pair(7, 3), shared)).raw("src")


def test_the_full_copy_reads_any_pair(copies, with_root):
    full, _ = copies
    raw = ParquetReadings(with_root(with_pair(7, 3), full)).raw("src")
    assert len(raw.time) > 0


def test_no_part_folder_is_left(copies):
    _, shared = copies
    assert not list(shared.glob("*.part"))


def test_cutting_a_cut_copy_for_other_pairs_raises(copies, tmp_path):
    _, shared = copies
    with pytest.raises(ParquetSettingsMismatch, match=r"src.*\(7, 3\)"):
        cut_copy(shared, tmp_path / "again", with_pair(7, 3))


def test_cutting_a_cut_copy_for_its_own_pairs_keeps_it(
    copies, tmp_path, same, with_root
):
    _, shared = copies
    again = tmp_path / "again"
    cut_copy(shared, again, SETTINGS)
    same(
        ParquetReadings(with_root(SETTINGS, again)).raw("src"),
        ParquetReadings(with_root(SETTINGS, shared)).raw("src"),
    )
