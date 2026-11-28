import functools
from collections.abc import Iterable, Iterator

import polars as pl
import pytest

from guardian_layer.ai.datasets.parquet.exceptions import ParquetManifestMissing
from guardian_layer.ai.datasets.parquet.export import (
    ParquetExporter,
    reading_frames,
    unsampled,
)
from guardian_layer.ai.datasets.parquet.manifest import read_manifest
from guardian_layer.models import PARQUET_SCHEMA
from guardian_layer.utils.dataset_config import DatasetSettings, InjectionSettings
from guardian_layer.utils.schema import LabeledReading

SETTINGS = DatasetSettings(
    injection=InjectionSettings(
        sample_seconds={"src": 31.0}, sample_every_hours={"src": 29}
    )
)


def given_load(
    readings: list[LabeledReading], name: str, settings: DatasetSettings
) -> list[LabeledReading]:
    return readings


def recording_load(
    readings: list[LabeledReading],
    seen: list[DatasetSettings],
    name: str,
    settings: DatasetSettings,
) -> list[LabeledReading]:
    seen.append(settings)
    return readings


def failing_stream(readings: list[LabeledReading]) -> Iterator[LabeledReading]:
    yield from readings[:5]
    raise OSError("disk went away")


def failing_load(
    readings: list[LabeledReading], name: str, settings: DatasetSettings
) -> Iterable[LabeledReading]:
    return failing_stream(readings)


def test_frames_hold_the_readings_in_loader_order(make_readings):
    readings = make_readings()
    frame = pl.concat(list(reading_frames(readings, chunk_rows=7)))
    assert frame.columns == list(PARQUET_SCHEMA)
    assert dict(frame.schema) == {k: v() for k, v in PARQUET_SCHEMA.items()}
    assert frame["timestamp"].to_list() == [
        r.sensor.timestamp.timestamp() for r in readings
    ]
    assert frame["packet_order"].to_list() == [
        r.sensor.metadata.packet_order for r in readings if r.sensor.metadata
    ]
    assert frame["label"].to_list() == [
        None if r.label is None else r.label.value for r in readings
    ]
    assert frame["lat"].null_count() == sum(
        r.sensor.metadata.lat is None for r in readings if r.sensor.metadata
    )


def test_chunks_split_at_chunk_rows(make_readings):
    sizes = [len(f) for f in reading_frames(make_readings()[:10], chunk_rows=4)]
    assert sizes == [4, 4, 2]


def test_a_reading_without_metadata_raises(make_readings):
    reading = make_readings()[0]
    bare = LabeledReading(sensor=reading.sensor.model_copy(update={"metadata": None}))
    with pytest.raises(ValueError, match="without metadata"):
        list(reading_frames([bare], chunk_rows=4))


def test_unsampled_drops_only_the_sampling():
    plain = unsampled(SETTINGS)
    assert plain.injection.sample_every_hours == {}
    assert plain.injection.sample_seconds == SETTINGS.injection.sample_seconds


def test_the_loader_runs_with_sampling_off(tmp_path, make_readings):
    seen: list[DatasetSettings] = []
    load = functools.partial(recording_load, make_readings(), seen)
    ParquetExporter(SETTINGS, load=load).export(["src"], tmp_path)
    assert seen[0].injection.sample_every_hours == {}


def test_export_writes_parts_and_the_manifest(tmp_path, make_readings):
    readings = make_readings()
    settings = SETTINGS.model_copy(
        update={"parquet": SETTINGS.parquet.model_copy(update={"chunk_rows": 100})}
    )
    load = functools.partial(given_load, readings)
    manifest = ParquetExporter(settings, load=load).export(["src"], tmp_path)
    entry = manifest.sources["src"]
    assert entry.rows == len(readings)
    assert entry.sensors == 6
    assert entry.start == min(r.sensor.timestamp.timestamp() for r in readings)
    assert entry.end == max(r.sensor.timestamp.timestamp() for r in readings)
    assert entry.cuts == []
    parts = sorted((tmp_path / "src").glob("*.parquet"))
    assert [p.name for p in parts[:2]] == ["part-00000.parquet", "part-00001.parquet"]
    assert entry.bytes == sum(p.stat().st_size for p in parts)
    assert pl.read_parquet(parts).height == len(readings)
    assert read_manifest(tmp_path) == manifest
    assert (tmp_path / "README.md").exists()


def test_a_failed_export_leaves_no_source(tmp_path, make_readings):
    load = functools.partial(failing_load, make_readings())
    with pytest.raises(OSError, match="disk went away"):
        ParquetExporter(SETTINGS, load=load).export(["src"], tmp_path)
    assert not (tmp_path / "src").exists()
    assert not (tmp_path / "src.part").exists()
    with pytest.raises(ParquetManifestMissing):
        read_manifest(tmp_path)


def test_a_second_export_keeps_the_other_sources(tmp_path, make_readings):
    load = functools.partial(given_load, make_readings())
    exporter = ParquetExporter(SETTINGS, load=load)
    exporter.export(["src"], tmp_path)
    manifest = exporter.export(["other"], tmp_path)
    assert sorted(manifest.sources) == ["other", "src"]
    assert sorted(read_manifest(tmp_path).sources) == ["other", "src"]


def test_exporting_again_replaces_the_source(tmp_path, make_readings):
    readings = make_readings()
    ParquetExporter(SETTINGS, load=functools.partial(given_load, readings)).export(
        ["src"], tmp_path
    )
    fewer = functools.partial(given_load, readings[:12])
    manifest = ParquetExporter(SETTINGS, load=fewer).export(["src"], tmp_path)
    assert manifest.sources["src"].rows == 12
    assert pl.read_parquet(tmp_path / "src" / "*.parquet").height == 12
