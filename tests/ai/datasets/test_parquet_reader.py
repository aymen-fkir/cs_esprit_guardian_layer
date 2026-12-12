import functools
import gzip
import logging
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from guardian_layer.ai.dataset_factory import DatasetFactory
from guardian_layer.ai.datasets.array_of_things import ArrayOfThings
from guardian_layer.ai.datasets.grid_frequency import GridFrequency
from guardian_layer.ai.datasets.parquet.exceptions import (
    ParquetCopyIncomplete,
    ParquetSettingsMismatch,
    ParquetSourceMissing,
)
from guardian_layer.ai.datasets.parquet.export import ParquetExporter
from guardian_layer.ai.datasets.parquet.reader import ParquetReadings, parquet_root
from guardian_layer.ai.datasets.windows import LabelledWindows
from guardian_layer.utils.dataset_config import (
    ArrayOfThingsSettings,
    DatasetSettings,
    InjectionSettings,
    get_dataset_settings,
)
from guardian_layer.utils.helpers import find_project_root

SRC = {"sample_seconds": {"src": 1800.0}}


@pytest.fixture
def reader_log(caplog):
    # the module logger gets caplog's handler directly, and must not also reach it
    # through the root, or every record is captured twice
    name = "guardian_layer.ai.datasets.parquet.reader"
    module_logger = logging.getLogger(name)
    propagate = module_logger.propagate
    module_logger.propagate = False
    module_logger.addHandler(caplog.handler)
    caplog.set_level(logging.DEBUG, logger=name)
    yield caplog
    module_logger.removeHandler(caplog.handler)
    module_logger.propagate = propagate


def config(**injection) -> DatasetSettings:
    return DatasetSettings(injection=InjectionSettings(**{**SRC, **injection}))


def raw_path(settings: DatasetSettings, source: str, readings):
    every_hours = settings.injection.sample_every_hours.get(source, 1)
    return LabelledWindows(settings).collect(source, readings, every_hours)


def given_load(readings, name: str, settings: DatasetSettings):
    return readings


def export_fake(settings, readings, out: Path) -> None:
    load = functools.partial(given_load, readings)
    ParquetExporter(settings, load=load).export(["src"], out)


def test_unsampled_source_equals_collect(tmp_path, make_readings, same, with_root):
    readings = make_readings()
    settings = config()
    export_fake(settings, readings, tmp_path)
    parquet = ParquetReadings(with_root(settings, tmp_path)).raw("src")
    same(parquet, raw_path(settings, "src", readings))


def test_a_copy_in_a_folder_with_glob_characters_reads(
    tmp_path, make_readings, same, with_root
):
    # polars would read "[1]" in the folder's path as a glob and find no part
    readings = make_readings()
    settings = config()
    copy = tmp_path / "copy [1]"
    export_fake(settings, readings, copy)
    parquet = ParquetReadings(with_root(settings, copy)).raw("src")
    same(parquet, raw_path(settings, "src", readings))


def test_a_source_folder_without_parts_is_missing(tmp_path, make_readings, with_root):
    settings = config()
    export_fake(settings, make_readings(), tmp_path)
    for part in (tmp_path / "src").glob("*.parquet"):
        part.unlink()
    with pytest.raises(ParquetSourceMissing, match="no Parquet part"):
        ParquetReadings(with_root(settings, tmp_path)).raw("src")


def test_sampled_source_equals_collect(tmp_path, make_readings, same, with_root):
    readings = make_readings(slots=200, period=1800.0)
    settings = config(sample_every_hours={"src": 29}, block_hours=2)
    export_fake(settings, readings, tmp_path)
    parquet = ParquetReadings(with_root(settings, tmp_path)).raw("src")
    expected = raw_path(settings, "src", readings)
    assert 0 < len(expected.time) < len(readings)
    same(parquet, expected)  # src is not pre-sampled: packet_order is the stored one


def aot_files(root: Path) -> None:
    """Two days of two Array of Things sensors every 10 minutes, with a skipped
    parameter row and an "NA" value."""
    lines = ["timestamp,node_id,subsystem,sensor,parameter,value_raw,value_hrf"]
    for i in range(2 * 144):
        moment = datetime(2018, 1, 1, tzinfo=UTC) + timedelta(minutes=10 * i)
        stamp = f"{moment:%Y/%m/%d %H:%M:%S}"
        lines.append(f"{stamp},001e0610e532,chemsense,co,concentration,10,{i % 7}.5")
        lines.append(f"{stamp},001e0610e540,metsense,htu21d,temperature,1,{i % 5}")
        if i % 9 == 0:
            lines.append(f"{stamp},001e0610e532,chemsense,id,id,1,1")
        if i % 11 == 0:
            lines.append(f"{stamp},001e0610e540,metsense,bmp180,pressure,1,NA")
    folder = root / "array_of_things"
    folder.mkdir()
    (folder / ArrayOfThingsSettings().data_file).write_bytes(
        gzip.compress(("\n".join(lines) + "\n").encode())
    )


def test_array_of_things_slice_equals_the_raw_path(tmp_path, same, with_root):
    aot_files(tmp_path)
    injection = InjectionSettings(
        sample_seconds={"array_of_things": 600.0},
        sample_every_hours={"array_of_things": 5},
        block_hours=2,
    )
    settings = DatasetSettings(root=str(tmp_path), injection=injection)
    expected = raw_path(settings, "array_of_things", ArrayOfThings(settings).load())
    ParquetExporter(settings).export(["array_of_things"], tmp_path / "pq")
    parquet = ParquetReadings(with_root(settings, tmp_path / "pq"))
    same(parquet.raw("array_of_things"), expected)  # packet_order recounted too


def grid_files(root: Path) -> None:
    """Two days of one grid station every 10 minutes, with a bad-quality row."""
    lines = ["Time;f50_KA;QI_KA"]
    for i in range(2 * 144):
        moment = datetime(2019, 3, 25) + timedelta(minutes=10 * i)
        quality = 2 if i % 13 == 0 else 0
        lines.append(f"{moment:%Y-%m-%d %H:%M:%S};{i % 9 - 4}.5;{quality}")
    folder = root / "grid_frequency"
    folder.mkdir()
    (folder / "FrequencyData__KA01__KA01.csv").write_text("\n".join(lines) + "\n")


def test_grid_frequency_slice_equals_the_raw_path(tmp_path, same, with_root):
    grid_files(tmp_path)
    injection = InjectionSettings(
        sample_seconds={"grid_frequency": 600.0},
        sample_every_hours={"grid_frequency": 5},
        block_hours=2,
    )
    settings = DatasetSettings(root=str(tmp_path), injection=injection)
    expected = raw_path(settings, "grid_frequency", GridFrequency(settings).load())
    ParquetExporter(settings).export(["grid_frequency"], tmp_path / "pq")
    parquet = ParquetReadings(with_root(settings, tmp_path / "pq"))
    same(parquet.raw("grid_frequency"), expected)


def test_max_readings_caps_and_warns(
    tmp_path, make_readings, same, with_root, reader_log
):
    readings = make_readings()
    settings = config(max_readings=10)
    export_fake(settings, readings, tmp_path)
    parquet = ParquetReadings(with_root(settings, tmp_path)).raw("src")
    same(parquet, raw_path(settings, "src", readings))
    assert len(parquet.time) == 10
    assert "Stopped reading at max_readings" in reader_log.text


def test_nothing_in_the_sampled_hours_raises_like_collect(
    tmp_path, make_readings, with_root
):
    readings = make_readings(slots=10, period=60.0)
    hour = int(readings[0].sensor.timestamp.timestamp() // 3600)
    every = next(n for n in range(3, 100) if hour % n >= 2)
    settings = config(sample_every_hours={"src": every}, block_hours=2)
    export_fake(settings, readings, tmp_path)
    with pytest.raises(ValueError, match="no reading") as raised:
        ParquetReadings(with_root(settings, tmp_path)).raw("src")
    with pytest.raises(ValueError) as collected:
        raw_path(settings, "src", readings)
    assert str(raised.value) == str(collected.value)


def test_a_source_not_exported_raises(tmp_path, make_readings, with_root):
    export_fake(config(), make_readings(), tmp_path)
    with pytest.raises(ParquetSourceMissing, match="jena"):
        ParquetReadings(with_root(config(), tmp_path)).raw("jena")


def test_a_pair_the_copy_lacks_raises(tmp_path, make_readings, with_root):
    settings = config(sample_every_hours={"src": 29})
    export_fake(settings, make_readings(), tmp_path)
    manifest = tmp_path / "manifest.json"  # as the cutter records a cut source
    manifest.write_text(manifest.read_text().replace('"cuts": []', '"cuts": [[29, 2]]'))
    other = config(sample_every_hours={"src": 31})
    with pytest.raises(ParquetSettingsMismatch, match=r"\(31, 2\)"):
        ParquetReadings(with_root(other, tmp_path)).raw("src")


def test_relative_root_resolves_from_the_project_root(with_root):
    settings = with_root(DatasetSettings(), Path("../datasets"))
    expected = (find_project_root() or Path.cwd()) / "../datasets"
    assert parquet_root(settings) == expected


def test_absolute_root_is_used_as_is(tmp_path, with_root):
    assert parquet_root(with_root(DatasetSettings(), tmp_path)) == tmp_path


def test_the_default_root_is_the_datasets_folder():
    expected = (find_project_root() or Path.cwd()) / "../datasets"
    assert parquet_root(DatasetSettings()) == expected


def jena_raw_exists() -> bool:
    settings = get_dataset_settings()
    root = find_project_root() or Path.cwd()
    return (root / settings.root / settings.jena.folder).is_dir()


@pytest.mark.skipif(not jena_raw_exists(), reason="raw jena dataset not present")
def test_jena_equals_the_raw_path(tmp_path, same, with_root):
    settings = get_dataset_settings()
    ParquetExporter(settings).export(["jena"], tmp_path)
    expected = raw_path(settings, "jena", DatasetFactory(settings).load("jena"))
    same(ParquetReadings(with_root(settings, tmp_path)).raw("jena"), expected)


def aot_settings(root: Path, **injection) -> DatasetSettings:
    injection = {
        "sample_seconds": {"array_of_things": 600.0},
        "sample_every_hours": {"array_of_things": 5},
        "block_hours": 2,
        **injection,
    }
    return DatasetSettings(root=str(root), injection=InjectionSettings(**injection))


def test_the_cap_is_applied_before_the_packet_order_recount(tmp_path, with_root):
    # a window function blocks the limit: recounting first would read every
    # filtered row of Array of Things before keeping max_readings of them
    aot_files(tmp_path)
    settings = aot_settings(tmp_path)
    ParquetExporter(settings).export(["array_of_things"], tmp_path / "pq")
    reader = ParquetReadings(with_root(settings, tmp_path / "pq"))
    plan = reader.scan(tmp_path / "pq" / "array_of_things", "array_of_things")
    # explain() lists the outermost step first: the recount must wrap the slice
    text = plan.explain()
    assert text.index("int_range") < text.index("SLICE")


def test_a_capped_presampled_read_equals_the_raw_path(tmp_path, same, with_root):
    aot_files(tmp_path)
    settings = aot_settings(tmp_path, max_readings=40)
    expected = raw_path(settings, "array_of_things", ArrayOfThings(settings).load())
    ParquetExporter(settings).export(["array_of_things"], tmp_path / "pq")
    parquet = ParquetReadings(with_root(settings, tmp_path / "pq"))
    same(parquet.raw("array_of_things"), expected)


def small_parts(settings: DatasetSettings) -> DatasetSettings:
    parquet = settings.parquet.model_copy(update={"chunk_rows": 50})
    return settings.model_copy(update={"parquet": parquet})


def test_a_missing_part_raises_instead_of_reading_less(
    tmp_path, make_readings, with_root
):
    settings = small_parts(config())
    export_fake(settings, make_readings(), tmp_path)
    (tmp_path / "src" / "part-00001.parquet").unlink()
    with pytest.raises(ParquetCopyIncomplete, match=r"src.*360.*310"):
        ParquetReadings(with_root(settings, tmp_path)).raw("src")


def test_a_listed_source_without_its_folder_raises(tmp_path, make_readings, with_root):
    export_fake(config(), make_readings(), tmp_path)
    shutil.rmtree(tmp_path / "src")
    with pytest.raises(ParquetSourceMissing, match="src"):
        ParquetReadings(with_root(config(), tmp_path)).raw("src")


def test_skipped_types_filtered_before_max_readings_and_equals_collect(
    tmp_path, make_readings, same, with_root, reader_log
):
    readings = make_readings(slots=60, period=1800.0)
    # 3 stations x 2 types ("temperature", "humidity"); skip humidity and cap tightly
    settings = config(skipped_types={"src": "^humid"}, max_readings=40)
    export_fake(settings, readings, tmp_path)
    reader = ParquetReadings(with_root(settings, tmp_path))
    plan = reader.scan(tmp_path / "src", "src").explain()
    assert plan.index("SLICE") < plan.index("contains")
    parquet = reader.raw("src")
    expected = raw_path(settings, "src", readings)
    same(parquet, expected)
    assert len(parquet.time) == 40
    assert "humidity" not in parquet.sensor_type.tolist()
    skipped_logs = [
        r
        for r in reader_log.records
        if r.levelno == logging.INFO and r.getMessage() == "Skipped sensor types"
    ]
    assert len(skipped_logs) == 1
    assert type(skipped_logs[0].sensors) is int and skipped_logs[0].sensors > 0
    assert type(skipped_logs[0].readings) is int and skipped_logs[0].readings > 0


def test_skipping_every_type_in_parquet_matches_collect_without_logging(
    tmp_path, make_readings, with_root, reader_log
):
    readings = make_readings(slots=20, period=1800.0)
    settings = config(skipped_types={"src": "."})
    export_fake(settings, readings, tmp_path)
    with pytest.raises(ValueError, match="no reading left after skipping") as pq_err:
        ParquetReadings(with_root(settings, tmp_path)).raw("src")
    with pytest.raises(ValueError) as raw_err:
        raw_path(settings, "src", readings)
    assert str(pq_err.value) == str(raw_err.value)
    assert not [
        r for r in reader_log.records if r.getMessage() == "Skipped sensor types"
    ]


def test_block_bounds_and_scan_block_match_modulo_filter_with_range_pruning(
    tmp_path, make_readings, with_root
):
    # 5 days at 30 min spacing; every_hours=48, block_hours=24 -> 3 blocks
    readings = make_readings(slots=5 * 48, period=1800.0)
    settings = config(sample_every_hours={"src": 48}, block_hours=24)
    export_fake(settings, readings, tmp_path)
    reader = ParquetReadings(with_root(settings, tmp_path))
    parts, _ = reader.verified_parts("src")
    bounds = reader.block_bounds("src", parts)
    assert len(bounds) >= 2
    for block in bounds:
        assert block.t_start == float(block.block_id * 48 * 3600)
        assert block.t_end == float((block.block_id * 48 + 24) * 3600)
    plan = reader.scan_block(parts, "src", bounds[0], ("timestamp", "value"))
    text = plan.explain()
    assert ">=" in text and "<" in text and "%" not in text
    frames = [
        reader.collect_block(parts, "src", block, ("timestamp", "sensor_id", "value"))
        for block in bounds
    ]
    combined = pl.concat([f for f in frames if f.height > 0])
    full = reader.frame(parts, "src").select("timestamp", "sensor_id", "value")
    assert combined.equals(full)


def test_block_bounds_rejects_unsampled_and_overlapping_sources(
    tmp_path, make_readings, with_root
):
    settings = config()
    export_fake(settings, make_readings(), tmp_path)
    reader = ParquetReadings(with_root(settings, tmp_path))
    parts, _ = reader.verified_parts("src")
    with pytest.raises(ValueError, match="every_hours"):
        reader.block_bounds("src", parts)
    overlap = config(sample_every_hours={"src": 24}, block_hours=24)
    with pytest.raises(ValueError, match="every_hours"):
        ParquetReadings(with_root(overlap, tmp_path)).block_bounds("src", parts)


def test_collect_block_warn_cap_false_caps_without_warning(
    tmp_path, make_readings, with_root, reader_log
):
    readings = make_readings(slots=3 * 48, period=1800.0)
    settings = config(sample_every_hours={"src": 48}, block_hours=24, max_readings=10)
    export_fake(settings, readings, tmp_path)
    reader = ParquetReadings(with_root(settings, tmp_path))
    parts, _ = reader.verified_parts("src")
    bounds = reader.block_bounds("src", parts)
    capped = reader.collect_block(
        parts, "src", bounds[0], ("timestamp", "value"), warn_cap=False
    )
    assert capped.height == 10
    assert "Stopped reading at max_readings" not in reader_log.text
    warned = reader.collect_block(
        parts, "src", bounds[0], ("timestamp", "value"), warn_cap=True
    )
    assert warned.height == 10
    assert "Stopped reading at max_readings" in reader_log.text


def test_sampled_source_skipped_types_pruned_summary_matches_raw(
    tmp_path, make_readings, same, with_root, reader_log
):
    readings = make_readings(slots=5 * 48, period=1800.0)
    settings = config(
        sample_every_hours={"src": 48},
        block_hours=24,
        skipped_types={"src": "^humid"},
    )
    export_fake(settings, readings, tmp_path)
    reader = ParquetReadings(with_root(settings, tmp_path))
    with patch.object(reader, "block_bounds", wraps=reader.block_bounds) as spy:
        parquet = reader.raw("src")
    spy.assert_called_once()
    expected = raw_path(settings, "src", readings)
    same(parquet, expected)
    skipped_logs = [
        r
        for r in reader_log.records
        if r.levelno == logging.INFO and r.getMessage() == "Skipped sensor types"
    ]
    assert len(skipped_logs) == 1
    # 3 stations have humidity; each sampled block covers 24h = 48 slots
    expected_skipped = sum(
        1
        for r in readings
        if r.sensor.metadata.type == "humidity"
        and int(r.sensor.timestamp.timestamp() // 3600) % 48 < 24
    )
    assert skipped_logs[0].sensors == 3
    assert skipped_logs[0].readings == expected_skipped


def test_block_bounds_empty_source_returns_empty_list(
    tmp_path, make_readings, with_root
):
    settings = config(sample_every_hours={"src": 48}, block_hours=24)
    export_fake(settings, make_readings(slots=1, period=1800.0), tmp_path)
    parts = tmp_path / "src"
    empty = pl.read_parquet(parts / "part-00000.parquet").head(0)
    empty.write_parquet(parts / "part-00000.parquet")
    reader = ParquetReadings(with_root(settings, tmp_path))
    assert reader.block_bounds("src", parts) == []


def test_scan_and_collect_block_filter_skipped_types_without_type_column(
    tmp_path, make_readings, with_root
):
    readings = make_readings(slots=5 * 48, period=1800.0)
    settings = config(
        sample_every_hours={"src": 48},
        block_hours=24,
        skipped_types={"src": "^humid"},
    )
    export_fake(settings, readings, tmp_path)
    reader = ParquetReadings(with_root(settings, tmp_path))
    parts, _ = reader.verified_parts("src")
    bounds = reader.block_bounds("src", parts)
    cols = ("timestamp", "sensor_id", "value")
    plan_text = reader.scan_block(parts, "src", bounds[0], cols).explain()
    assert "contains" in plan_text
    frames = [reader.collect_block(parts, "src", block, cols) for block in bounds]
    combined = pl.concat([f for f in frames if f.height > 0])
    assert combined.columns == list(cols)
    assert not any(":humidity" in sid for sid in combined["sensor_id"].to_list())
    full = reader.frame(parts, "src").select(*cols)
    assert combined.equals(full)


def test_nothing_in_sampled_hours_with_skipped_types_raises_empty_not_skipped(
    tmp_path, make_readings, with_root, reader_log
):
    readings = make_readings(slots=10, period=60.0)
    hour = int(readings[0].sensor.timestamp.timestamp() // 3600)
    every = next(n for n in range(3, 100) if hour % n >= 2)
    settings = config(
        sample_every_hours={"src": every},
        block_hours=2,
        skipped_types={"src": "^humid"},
    )
    export_fake(settings, readings, tmp_path)
    with pytest.raises(
        ValueError,
        match=r"no reading \(empty source, or none in the sampled hours\)",
    ) as pq_err:
        ParquetReadings(with_root(settings, tmp_path)).raw("src")
    with pytest.raises(ValueError) as raw_err:
        raw_path(settings, "src", readings)
    assert str(pq_err.value) == str(raw_err.value)
    assert not [
        r for r in reader_log.records if r.getMessage() == "Skipped sensor types"
    ]
