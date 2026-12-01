from __future__ import annotations

import pytest
from dataset_builder_fakes import (
    MemoryObjectVerifier,
    MemoryUploader,
    StubLabeler,
    seed_readings,
)
from sqlalchemy import create_engine

from guardian_layer.ai.dataset_builder import build_dataset
from guardian_layer.ai.dataset_builder.builders.parquet import ParquetDatasetBuilder
from guardian_layer.ai.dataset_builder.factory import DatasetBuilderFactory
from guardian_layer.ai.dataset_builder.interface.builder import DatasetBuilder
from guardian_layer.ai.dataset_builder.pipeline.service import default_service
from guardian_layer.storage import create_schema


def test_default_builder_registered() -> None:
    assert "parquet" in DatasetBuilderFactory.names()


def test_build_uses_registered_builder() -> None:
    engine = create_engine("sqlite+pysqlite:///:memory:")
    create_schema(engine)
    end = seed_readings(engine, hours=6, sensors=2)
    uploader = MemoryUploader()
    result = build_dataset(
        "short",
        end,
        engine=engine,
        uploader=uploader,
        verifier=MemoryObjectVerifier(uploader.objects),
        labeler=StubLabeler(keys=["mean", "sample_count"]),
        builder_name="parquet",
    )
    assert result.row_count == 24  # 12 half-hour windows x 2 sensors


def test_factory_injects_service() -> None:
    service = default_service()
    builder = DatasetBuilderFactory(service).create("parquet")
    assert isinstance(builder, ParquetDatasetBuilder)
    assert isinstance(builder, DatasetBuilder)
    assert builder._service is service


def test_unknown_builder_name() -> None:
    with pytest.raises(ValueError, match="unknown dataset builder"):
        DatasetBuilderFactory(default_service()).create("nope")


class _OtherParquet(ParquetDatasetBuilder):
    """A different class trying to take the ``parquet`` name."""


def test_a_name_cannot_be_registered_twice() -> None:
    with pytest.raises(ValueError, match="already registered"):
        DatasetBuilderFactory.register("parquet")(_OtherParquet)
    assert DatasetBuilderFactory.registry["parquet"] is ParquetDatasetBuilder
