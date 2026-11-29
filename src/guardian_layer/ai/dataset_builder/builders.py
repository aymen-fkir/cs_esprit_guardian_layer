"""Registered dataset builders."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Engine

from guardian_layer.ai.dataset_builder.builder import (
    DatasetBuildService,
    Horizon,
)
from guardian_layer.ai.dataset_builder.factory import DatasetBuilderFactory
from guardian_layer.ai.dataset_builder.labeling import Labeler
from guardian_layer.ai.dataset_builder.schema import DatasetBuildResult
from guardian_layer.ai.dataset_builder.storage_upload import Uploader


@DatasetBuilderFactory.register("parquet")
class ParquetDatasetBuilder:
    """Default builder: labeled windows to immutable Parquet artifact."""

    def __init__(self, service: DatasetBuildService | None = None) -> None:
        self._service = service or DatasetBuildService()

    def build(
        self,
        horizon: Horizon,
        end_time: datetime,
        *,
        engine: Engine,
        uploader: Uploader,
        labeler: Labeler | None = None,
        register_schema: bool = True,
    ) -> DatasetBuildResult:
        return self._service.build(
            horizon,
            end_time,
            engine=engine,
            uploader=uploader,
            labeler=labeler,
            register_schema=register_schema,
        )
