from datetime import UTC, datetime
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
    TransformedWindow,
    create_schema,
    insert_batch,
    parse_iso_timestamp,
    recreate_schema,
)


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


def test_storage_schema_and_batch_writes() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(engine)

    tables = set(inspect(engine).get_table_names())
    assert "raw_readings" not in tables
    assert tables == {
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

    processed_rows = [
        {
            "reading_id": f"r-water-1-{i}",
            "sensor_id": "water-1",
            "timestamp": end,
            "value": 1.5,
            "unit": "m",
            "quality_flags": ["validated"],
        }
        for i in range(100)
    ]

    insert_statements: list[str] = []

    def count_inserts(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: bool,
    ) -> None:
        if statement.startswith("INSERT INTO processed_readings"):
            insert_statements.append(statement)

    event.listen(engine, "before_cursor_execute", count_inserts)

    assert insert_batch(engine, ProcessedReading, processed_rows) == 100
    assert len(insert_statements) == 1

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
        all_processed = session.scalars(
            select(ProcessedReading).order_by(ProcessedReading.id)
        ).all()
        assert len(all_processed) == 100
        processed = all_processed[0]
        transformed = session.scalars(select(TransformedWindow)).one()
        output = session.scalars(select(ModelOutput)).one()
        feature_source = session.scalars(select(ModelFeatureSource)).one()

        assert processed.reading_id == "r-water-1-0"
        assert processed.quality_flags == ["validated"]
        assert transformed.features["rate_of_change"] == 0.1
        assert output.transformed_window_id == transformed.id
        assert output.is_anomaly is True
        assert feature_source.feature_keys == [
            "rate_of_change",
            "rolling_variance",
        ]


def test_insert_batch_rejects_unknown_columns() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(engine)

    row = {
        "reading_id": "r-1",
        "sensor_id": "water-1",
        "timestamp": parse_iso_timestamp("2026-10-02T12:00:20Z"),
        "value": 1.5,
        "unit": "m",
        "unknown_col": "bad",
    }

    with pytest.raises(ValueError, match="unknown_col"):
        insert_batch(engine, ProcessedReading, [row])


def test_postgresql_schema_uses_timezone_and_jsonb() -> None:
    assert "raw_readings" not in Base.metadata.tables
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

    assert "TIMESTAMP WITH TIME ZONE" in processed_ddl
    assert "JSONB" in processed_ddl
    assert "JSONB" in transformed_ddl


def test_recreate_schema_replaces_an_existing_table() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")

    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE processed_readings (id INTEGER PRIMARY KEY)"
        )
        connection.exec_driver_sql("INSERT INTO processed_readings (id) VALUES (1)")

    recreate_schema(engine)

    schema = inspect(engine)

    assert set(schema.get_table_names()) == {
        "processed_readings",
        "transformed_windows",
        "model_outputs",
        "model_feature_sources",
        "dataset_build_checkpoints",
        "dataset_build_artifacts",
    }

    assert {column["name"] for column in schema.get_columns("processed_readings")} == {
        "id",
        "reading_id",
        "sensor_id",
        "cluster_id",
        "timestamp",
        "value",
        "unit",
        "metadata",
        "quality_flags",
        "processed_at",
    }

    with Session(engine) as session:
        assert session.scalars(select(ProcessedReading)).all() == []
