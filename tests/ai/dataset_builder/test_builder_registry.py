from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import create_engine

from guardian_layer.ai.dataset_builder.builder import build_dataset
from guardian_layer.ai.dataset_builder.factory import DatasetBuilderFactory
from guardian_layer.ai.dataset_builder.labeling import StubLabeler
from guardian_layer.ai.dataset_builder.storage_upload import MemoryUploader
from guardian_layer.storage import TransformedWindow, create_schema


def _seed_short_windows(engine) -> datetime:
    from sqlalchemy.orm import Session

    start = datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    latest = start
    for i in range(12):
        end = start + timedelta(hours=0.5 * (i + 1))
        latest = end
        rows.append(
            TransformedWindow(
                sensor_id=f"s{i % 2}",
                window_start=end - timedelta(seconds=20),
                window_end=end,
                features={"f1": float(i), "f2": float(i) * 0.1, "sample_count": 12.0},
            )
        )
    with Session(engine) as session:
        session.add_all(rows)
        session.commit()
    return latest


def test_default_builder_registered() -> None:
    assert "parquet" in DatasetBuilderFactory.names()


def test_build_uses_registered_builder() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(engine)
    end = _seed_short_windows(engine)
    result = build_dataset(
        "short",
        end,
        engine=engine,
        uploader=MemoryUploader(),
        labeler=StubLabeler(keys=["f1", "f2", "sample_count"]),
        builder_name="parquet",
    )
    assert result.row_count == 12
