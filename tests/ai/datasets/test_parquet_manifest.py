import math

import pytest
from pydantic import ValidationError

from guardian_layer.ai.datasets.parquet.exceptions import ParquetManifestMissing
from guardian_layer.ai.datasets.parquet.manifest import (
    current_pair,
    cut_pairs,
    loader_settings,
    mismatch,
    read_manifest,
    write_manifest,
)
from guardian_layer.models import ParquetManifest, SourceEntry
from guardian_layer.utils.dataset_config import DatasetSettings


def test_the_parquet_settings_have_no_root_of_their_own():
    # datasets.root is the copy's folder: one root for every read
    assert "root" not in DatasetSettings().parquet.model_dump()


def test_a_manifest_round_trips_through_json():
    entry = SourceEntry(
        rows=3,
        sensors=1,
        start=0.0,
        end=60.0,
        bytes=10,
        loader={"folder": "x"},
        cuts=[(745, 2), (1801, 24)],
    )
    manifest = ParquetManifest(sources={"src": entry})
    assert ParquetManifest.model_validate_json(manifest.model_dump_json()) == manifest


def test_a_nan_span_is_rejected():
    with pytest.raises(ValidationError):
        SourceEntry(rows=0, sensors=0, start=math.nan, end=0.0, bytes=0, loader={})


def entry_for(settings: DatasetSettings, source: str) -> SourceEntry:
    """An exported entry as the exporter and cutter would record it."""
    return SourceEntry(
        rows=1,
        sensors=1,
        start=0.0,
        end=1.0,
        bytes=1,
        loader=loader_settings(settings, source),
        cuts=cut_pairs(settings, source),
    )


def with_sampling(settings: DatasetSettings, **every: int) -> DatasetSettings:
    injection = settings.injection.model_copy(update={"sample_every_hours": every})
    return settings.model_copy(update={"injection": injection})


def test_cut_pairs_follow_the_short_and_long_settings():
    s = DatasetSettings()
    assert cut_pairs(s, "array_of_things") == [(745, 2), (1801, 24)]
    assert cut_pairs(s, "grid_frequency") == [(53, 2)]
    assert cut_pairs(s, "jena") == []


def test_the_long_settings_read_their_own_pair():
    long = DatasetSettings().long_window(86400.0)
    assert current_pair(long, "array_of_things") == (1801, 24)


def test_a_recorded_pair_is_readable():
    s = DatasetSettings()
    assert mismatch(entry_for(s, "array_of_things"), "array_of_things", s) is None
    long = s.long_window(86400.0)
    assert mismatch(entry_for(s, "array_of_things"), "array_of_things", long) is None


def test_an_unrecorded_pair_names_source_and_both_values():
    s = DatasetSettings()
    other = with_sampling(s, array_of_things=1)
    message = mismatch(entry_for(s, "array_of_things"), "array_of_things", other)
    assert message is not None
    assert "array_of_things" in message
    assert "(1, 2)" in message and "(745, 2)" in message


def test_a_long_read_of_a_grid_source_is_not_in_the_cut():
    s = DatasetSettings()
    long = s.long_window(86400.0)
    assert mismatch(entry_for(s, "grid_frequency"), "grid_frequency", long)


def test_an_uncut_entry_accepts_any_pair():
    s = DatasetSettings()
    entry = entry_for(s, "jena")
    assert mismatch(entry, "jena", with_sampling(s, jena=29)) is None


def test_a_changed_loader_setting_is_a_mismatch():
    s = DatasetSettings()
    entry = entry_for(s, "array_of_things")
    aot = s.array_of_things.model_copy(update={"skipped_sensors": {}})
    changed = s.model_copy(update={"array_of_things": aot})
    message = mismatch(entry, "array_of_things", changed)
    assert message is not None and "skipped_sensors" in message


def test_a_source_without_a_settings_section_has_no_loader_settings():
    assert loader_settings(DatasetSettings(), "src") == {}


def test_a_missing_manifest_raises(tmp_path):
    with pytest.raises(ParquetManifestMissing):
        read_manifest(tmp_path)


def test_a_written_manifest_reads_back_with_a_readme(tmp_path):
    manifest = ParquetManifest(sources={"jena": entry_for(DatasetSettings(), "jena")})
    write_manifest(tmp_path, manifest)
    assert read_manifest(tmp_path) == manifest
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "jena" in readme and "packet_order" in readme
    assert not list(tmp_path.glob("*.part"))
