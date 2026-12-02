import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest
from sqlalchemy import create_engine, event, inspect, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session
from sqlalchemy.schema import CreateTable

from guardian_layer.storage import (
    Base,
    DatasetBuildArtifact,
    DatasetBuildCheckpoint,
    ModelFeatureSource,
    ModelOutput,
    ProcessedReading,
    RawReading,
    TransformedWindow,
    create_schema,
    insert_batch,
    parse_iso_timestamp,
    recreate_schema,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mocks.telemetry_generator import generate  # noqa: E402


def test_timestamp_is_iso_8601_with_timezone() -> None:
    assert parse_iso_timestamp("2026-10-02T13:30:00+01:00") == datetime(
        2026, 10, 2, 12, 30, tzinfo=UTC
    )
    assert parse_iso_timestamp("2026-10-02T12:30:00Z") == datetime(
        2026, 10, 2, 12, 30, tzinfo=UTC
    )
    with pytest.raises(ValueError, match="timezone offset"):
        parse_iso_timestamp("2026-10-02T12:30:00")
    with pytest.raises(TypeError, match="ISO 8601 string"):
        parse_iso_timestamp(cast(str, 123))


def test_five_table_schema_and_batch_writes() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(engine)

    assert set(inspect(engine).get_table_names()) == {
        "raw_readings",
        "processed_readings",
        "transformed_windows",
        "model_outputs",
        "model_feature_sources",
        "dataset_build_checkpoints",
        "dataset_build_artifacts",
    }
    assert DatasetBuildCheckpoint.__tablename__ == "dataset_build_checkpoints"
    assert DatasetBuildArtifact.__tablename__ == "dataset_build_artifacts"

    start = parse_iso_timestamp("2026-10-02T12:00:00Z")
    end = parse_iso_timestamp("2026-10-02T12:00:20Z")

    raw_rows = [{"data": {"sensor_id": "water-1", "value": 1.5}} for _ in range(100)]

    insert_statements: list[str] = []

    def count_inserts(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        if statement.startswith("INSERT INTO raw_readings"):
            insert_statements.append(statement)

    event.listen(engine, "before_cursor_execute", count_inserts)

    assert insert_batch(engine, RawReading, raw_rows) == 100
    assert len(insert_statements) == 1

    assert (
        insert_batch(
            engine,
            ProcessedReading,
            [
                {
                    "raw_reading_id": 1,
                    "sensor_id": "water-1",
                    "timestamp": end,
                    "value": 1.5,
                    "unit": "m",
                    "quality_flags": ["validated"],
                }
            ],
        )
        == 1
    )

    assert (
        insert_batch(
            engine,
            TransformedWindow,
            [
                {
                    "sensor_id": "water-1",
                    "window_start": start,
                    "window_end": end,
                    "features": {
                        "rate_of_change": 0.1,
                        "rolling_variance": 0.02,
                    },
                }
            ],
        )
        == 1
    )

    assert (
        insert_batch(
            engine,
            ModelOutput,
            [
                {
                    "transformed_window_id": 1,
                    "sensor_id": "water-1",
                    "window_end": end,
                    "score": 0.8,
                    "is_anomaly": True,
                    "model_name": "short_window",
                    "model_version": "baseline-1",
                    "mlflow_run_id": "run-123",
                }
            ],
        )
        == 1
    )

    assert (
        insert_batch(
            engine,
            ModelFeatureSource,
            [
                {
                    "model_name": "short_window",
                    "model_version": "baseline-1",
                    "source_table": "transformed_windows",
                    "feature_keys": ["rate_of_change", "rolling_variance"],
                }
            ],
        )
        == 1
    )

    with Session(engine) as session:
        assert len(session.scalars(select(RawReading)).all()) == 100

        processed = session.scalars(select(ProcessedReading)).one()
        transformed = session.scalars(select(TransformedWindow)).one()
        output = session.scalars(select(ModelOutput)).one()
        feature_source = session.scalars(select(ModelFeatureSource)).one()

        assert processed.raw_reading_id == 1
        assert processed.quality_flags == ["validated"]
        assert transformed.features["rate_of_change"] == 0.1
        assert output.transformed_window_id == transformed.id
        assert output.is_anomaly is True
        assert feature_source.feature_keys == [
            "rate_of_change",
            "rolling_variance",
        ]


def test_generator_messages_are_stored_intact() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(engine)

    telemetry, _ = generate(duration=2)
    rows = [{"data": message} for message in telemetry]

    assert insert_batch(engine, RawReading, rows) == len(telemetry)

    with Session(engine) as session:
        stored = session.scalars(select(RawReading).order_by(RawReading.id)).all()

    assert [reading.data for reading in stored] == telemetry


def test_insert_batch_rejects_unknown_columns() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(engine)

    row = {
        "data": {"sensor_id": "water-1"},
        "sensor_id": "water-1",
    }

    with pytest.raises(ValueError, match="sensor_id"):
        insert_batch(engine, RawReading, [row])


def test_postgresql_schema_uses_timezone_and_jsonb() -> None:
    raw_ddl = str(
        CreateTable(Base.metadata.tables["raw_readings"]).compile(
            dialect=postgresql.dialect()
        )
    )
    processed_ddl = str(
        CreateTable(Base.metadata.tables["processed_readings"]).compile(
            dialect=postgresql.dialect()
        )
    )
    transformed_ddl = str(
        CreateTable(Base.metadata.tables["transformed_windows"]).compile(
            dialect=postgresql.dialect()
        )
    )

    assert "JSONB" in raw_ddl
    assert "TIMESTAMP WITH TIME ZONE" in processed_ddl
    assert "JSONB" in processed_ddl
    assert "JSONB" in transformed_ddl


def test_recreate_schema_replaces_an_existing_table() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")

    with engine.begin() as connection:
        connection.exec_driver_sql("CREATE TABLE raw_readings (id INTEGER PRIMARY KEY)")
        connection.exec_driver_sql("INSERT INTO raw_readings (id) VALUES (1)")

    recreate_schema(engine)

    schema = inspect(engine)

    assert set(schema.get_table_names()) == {
        "raw_readings",
        "processed_readings",
        "transformed_windows",
        "model_outputs",
        "model_feature_sources",
        "dataset_build_checkpoints",
        "dataset_build_artifacts",
    }

    assert {column["name"] for column in schema.get_columns("raw_readings")} == {
        "id",
        "data",
    }

    with Session(engine) as session:
        assert session.scalars(select(RawReading)).all() == []
