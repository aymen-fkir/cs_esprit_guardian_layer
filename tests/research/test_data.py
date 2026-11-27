"""The data helpers moved out of the notebook (#134)."""

import functools
import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from guardian_layer.ai.dataset_factory import DatasetFactory
from guardian_layer.ai.datasets.parquet.exceptions import ParquetSettingsMismatch
from guardian_layer.ai.datasets.parquet.export import ParquetExporter
from guardian_layer.ai.datasets.windows import LabelledWindows
from guardian_layer.utils.dataset_config import (
    DatasetSettings,
    InjectionSettings,
    get_dataset_settings,
)
from guardian_layer.utils.schema import LabeledReading, Metadata, Sensor
from research.shared import data
from research.shared.data import (
    get_readings_cache,
    read_key,
    reset_readings_cache,
    train_kinds,
)
from research.shared.paths import cache_root, research_root
from research.shared.report import frame_rows, markdown_table, rows_frame
from research.shared.settings import get_research_settings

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


# sources for the datasets table: "nab" is reported only; each name picks a fake row
FAKE_NAMES = ["intel_lab", "gone", "broken", "nab", "short", "wide"]
FAKE_LABELS = {"1": ["spike", "drift"], "no label": ["spoof"]}


def fake_dataset_row(
    name: str, method: str, seed: int, by_label: dict[str, list[str]]
) -> dict[str, str]:
    """A cheap dataset_row: missing, failing, short and long rows by name."""
    if name == "gone":
        raise FileNotFoundError(name)
    if name == "broken":
        raise ValueError("bad | row")
    cells = {"status": "ok", "method": method, "seed": str(seed)}
    if name in ("intel_lab", "wide"):
        cells |= {label: ",".join(kinds) for label, kinds in by_label.items()}
    return cells


def sequential_datasets_build(
    names: list[str], method: str, seed: int, by_label: dict[str, list[str]]
) -> pd.DataFrame:
    """datasets_build as it was before #134 ran it in parallel, copied as it was."""
    common = get_research_settings().common
    rows: dict[str, dict[str, str]] = {}
    for name in names:
        title = f"{name} (reported only)" if name in common.reported_only else name
        try:
            rows[title] = data.dataset_row(name, method, seed, by_label)
        except FileNotFoundError:
            rows[title] = {"status": "missing"}
        except ValueError as error:
            rows[title] = {"status": f"error: {error}".replace("|", "/")}
        print(f"{title}: " + ", ".join(f"{k} {v}" for k, v in rows[title].items()))
    columns = max(rows.values(), key=len)
    return rows_frame(
        {name: dict.fromkeys(columns, "") | row for name, row in rows.items()}
    )


def test_datasets_build_equals_the_sequential_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(data, "dataset_row", fake_dataset_row)
    expected = sequential_datasets_build(FAKE_NAMES, "haar", 2, FAKE_LABELS)
    expected_out = capsys.readouterr().out
    frame = data.datasets_build(FAKE_NAMES, "haar", 2, FAKE_LABELS)
    assert capsys.readouterr().out == expected_out
    pd.testing.assert_frame_equal(frame, expected)
    assert markdown_table(frame_rows(frame)) == markdown_table(frame_rows(expected))
    assert frame.loc["gone", "status"] == "missing"
    assert frame.loc["broken", "status"] == "error: bad / row"
    assert "nab (reported only)" in frame.index


def test_datasets_build_reports_unconfigured_sources() -> None:
    # the real dataset_row: unconfigured sources read no data
    frame = data.datasets_build(["no_such_a", "no_such_b"], "haar", 0, FAKE_LABELS)
    assert frame_rows(frame) == {
        "no_such_a": {"status": "not configured"},
        "no_such_b": {"status": "not configured"},
    }


def parquet_readings() -> list[LabeledReading]:
    start = pd.Timestamp("2004-01-01", tz="UTC").to_pydatetime()
    return [
        LabeledReading(
            sensor=Sensor(
                sensor_id=f"src:{station}:t",
                cluster_id="src:t",
                value=float(slot + station),
                unit="u",
                timestamp=start + pd.Timedelta(seconds=31 * slot).to_pytimedelta(),
                metadata=Metadata(packet_order=slot + 1, type="t"),
            )
        )
        for slot in range(40)
        for station in (1, 2)
    ]


def given_load(
    readings: list[LabeledReading], name: str, settings: DatasetSettings
) -> list[LabeledReading]:
    return readings


def no_raw_read(factory: DatasetFactory, name: str) -> list[LabeledReading]:
    raise AssertionError("the raw files were read")


def exported(tmp_path: Path, readings: list[LabeledReading]) -> DatasetSettings:
    """Settings whose root is a Parquet copy of ``readings`` as source ``src``."""
    settings = DatasetSettings(
        root=str(tmp_path / "pq"),
        injection=InjectionSettings(sample_seconds={"src": 31.0}),
    )
    load = functools.partial(given_load, readings)
    ParquetExporter(settings, load=load).export(["src"], tmp_path / "pq")
    return settings


def test_source_readings_reads_the_parquet_copy_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GUARDIAN_DATA_DIR", str(tmp_path / "cache"))
    readings = parquet_readings()
    settings = exported(tmp_path, readings)
    monkeypatch.setattr(DatasetFactory, "load", no_raw_read)
    got = data.source_readings("src", settings)
    expected = LabelledWindows(settings).read("src", readings)
    np.testing.assert_array_equal(got.readings.value, expected.readings.value)
    np.testing.assert_array_equal(got.readings.slot, expected.readings.slot)
    np.testing.assert_array_equal(got.sensors.sensor_id, expected.sensors.sensor_id)


def test_source_readings_survives_info_logs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # the "Read source" info record carries sensors=<count>, not a list of names
    monkeypatch.setenv("GUARDIAN_DATA_DIR", str(tmp_path / "cache"))
    caplog.set_level(logging.INFO, logger="guardian_layer.ai.datasets.windows")
    settings = exported(tmp_path, parquet_readings())
    data.source_readings("src", settings)
    assert get_readings_cache().fast_sensors["src"] == []


def test_a_changed_loader_setting_skips_the_cached_readings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # a warm cache must not hide the Parquet copy's refusal of other loader settings
    monkeypatch.setenv("GUARDIAN_DATA_DIR", str(tmp_path / "cache"))
    settings = DatasetSettings(
        root=str(tmp_path / "pq"),
        injection=InjectionSettings(sample_seconds={"jena": 31.0}),
    )
    load = functools.partial(given_load, parquet_readings())
    ParquetExporter(settings, load=load).export(["jena"], tmp_path / "pq")
    data.source_readings("jena", settings)  # fills the cache
    changed = settings.model_copy(
        update={"jena": settings.jena.model_copy(update={"folder": "other"})}
    )
    with pytest.raises(ParquetSettingsMismatch, match="jena: loader settings changed"):
        data.source_readings("jena", changed)
