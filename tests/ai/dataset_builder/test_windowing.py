"""Window cutting (``WindowFeatures``) and reading (``ReadingSource``) for #140."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from dataset_builder_fakes import START, seed_readings
from pydantic import ValidationError
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from guardian_layer.ai.dataset_builder.errors import MissingFeaturesError
from guardian_layer.ai.dataset_builder.pipeline.reader import ReadingSource
from guardian_layer.ai.dataset_builder.pipeline.windowing import WindowFeatures
from guardian_layer.ai.dataset_builder.schema import WindowRow
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.storage import ProcessedReading, RawReading, create_schema
from guardian_layer.utils.schema import Sensor

HALF_HOUR = 1800.0


def _count_per_sensor(
    preprocessor: PreProcess, decompose: Decompose, method: str, window: list[Sensor]
) -> dict[str, dict[str, float]]:
    """A stand-in feature function: how many readings each sensor has."""
    counts: dict[str, dict[str, float]] = {}
    for reading in window:
        entry = counts.setdefault(reading.sensor_id, {"n": 0.0})
        entry["n"] += 1.0
    return counts


def _features() -> WindowFeatures:
    return WindowFeatures(PreProcess(), Decompose(), {"short": _count_per_sensor})


def _reading(sensor_id: str, minutes: float) -> Sensor:
    return Sensor(
        sensor_id=sensor_id,
        cluster_id="c",
        value=1.0,
        unit="m",
        timestamp=START + timedelta(minutes=minutes),
    )


def _spans(rows: list[WindowRow]) -> list[tuple[str, datetime, datetime, float]]:
    return [(r.sensor_id, r.window_start, r.window_end, r.features["n"]) for r in rows]


def test_windows_sit_on_the_utc_grid_not_on_the_first_reading() -> None:
    readings = [_reading("s0", m) for m in (10, 20, 40)] + [_reading("s1", 50)]
    rows = _features().build(
        "short", readings, window_seconds=HALF_HOUR, end_time=START + timedelta(hours=1)
    )
    half = START + timedelta(minutes=30)
    hour = START + timedelta(hours=1)
    # the first window starts at 00:00 though the data starts at 00:10
    assert _spans(rows) == [
        ("s0", START, half, 2.0),
        ("s0", half, hour, 1.0),
        ("s1", half, hour, 1.0),
    ]


def test_window_still_open_at_end_time_is_not_built() -> None:
    readings = [_reading("s0", m) for m in (10, 40, 70)]
    rows = _features().build(
        "short",
        readings,
        window_seconds=HALF_HOUR,
        end_time=START + timedelta(hours=1, minutes=15),
    )
    assert max(r.window_end for r in rows) == START + timedelta(hours=1)
    assert len(rows) == 2


def test_gap_without_readings_gives_no_rows() -> None:
    readings = [_reading("s0", 10), _reading("s0", 130)]
    rows = _features().build(
        "short", readings, window_seconds=HALF_HOUR, end_time=START + timedelta(hours=3)
    )
    assert [r.window_start for r in rows] == [START, START + timedelta(hours=2)]


def test_validate_features_names_the_row_and_the_missing_keys() -> None:
    row = WindowRow(
        sensor_id="s3",
        window_start=START,
        window_end=START + timedelta(minutes=30),
        features={"mean": 1.0},
    )
    features = _features()
    features.validate_features([row], ["mean"])  # all present: no error
    with pytest.raises(MissingFeaturesError) as missing:
        features.validate_features([row], ["mean", "zeta", "alpha"])
    assert missing.value.sensor_id == "s3"
    assert missing.value.window_end == row.window_end
    assert missing.value.missing == ["alpha", "zeta"]


@pytest.fixture
def engine() -> Engine:
    eng = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(eng)
    return eng


def test_reader_range_includes_start_and_excludes_end(engine: Engine) -> None:
    seed_readings(engine, hours=1, sensors=1, step_seconds=600.0)  # 00:00 … 00:50
    readings = ReadingSource().fetch(
        engine,
        start=START + timedelta(minutes=10),
        end=START + timedelta(minutes=30),
    )
    assert [r.timestamp for r in readings] == [
        START + timedelta(minutes=10),
        START + timedelta(minutes=20),
    ]
    assert all(r.timestamp.tzinfo == UTC for r in readings)
    assert readings[0].metadata is not None


def test_reader_without_start_reads_from_the_beginning(engine: Engine) -> None:
    seed_readings(engine, hours=1, sensors=2, step_seconds=600.0)
    readings = ReadingSource().fetch(engine, start=None, end=START + timedelta(hours=1))
    assert len(readings) == 12


def test_reader_raises_on_invalid_stored_metadata(engine: Engine) -> None:
    with Session(engine) as session:
        raw = RawReading(data={})
        session.add(raw)
        session.flush()
        session.add(
            ProcessedReading(
                raw_reading_id=raw.id,
                sensor_id="s0",
                timestamp=START,
                value=1.0,
                unit="m",
                sensor_metadata={"type": "water_level"},  # no packet_order
            )
        )
        session.commit()
    with pytest.raises(ValidationError):
        ReadingSource().fetch(engine, start=None, end=START + timedelta(hours=1))
