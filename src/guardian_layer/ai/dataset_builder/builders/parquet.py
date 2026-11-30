"""Parquet dataset builder registration."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Engine

from guardian_layer.ai.dataset_builder.factory import DatasetBuilderFactory
from guardian_layer.ai.dataset_builder.pipeline.labeling import Labeler
from guardian_layer.ai.dataset_builder.pipeline.parquet_io import ParquetSerializer
from guardian_layer.ai.dataset_builder.pipeline.service import DatasetBuildService
from guardian_layer.ai.dataset_builder.schema import DatasetBuildResult, Horizon
from guardian_layer.ai.dataset_builder.storage.upload import Uploader
from guardian_layer.ai.dataset_builder.storage.verify import ObjectVerifier


@DatasetBuilderFactory.register("parquet")
class ParquetDatasetBuilder:
    """Labeled windows → immutable Parquet object in storage."""

    def __init__(
        self,
        service: DatasetBuildService | None = None,
        serializer: ParquetSerializer | None = None,
    ) -> None:
        self._service = service or DatasetBuildService()
        self._serializer = serializer or ParquetSerializer()

    def build(
        self,
        horizon: Horizon,
        end_time: datetime,
        *,
        engine: Engine,
        uploader: Uploader,
        verifier: ObjectVerifier,
        labeler: Labeler | None = None,
        register_schema: bool = True,
    ) -> DatasetBuildResult:
        batch = self._service.prepare(
            horizon,
            end_time,
            engine=engine,
            labeler=labeler,
            register_schema=register_schema,
        )
        artifact = self._serializer.serialize(batch.split_rows, batch.feature_keys)
        object_path = self._object_path(
            horizon=batch.horizon,
            hash_prefix=artifact.hash_prefix,
            time_end=batch.time_end,
        )
        if verifier.exists(path=object_path):
            raise FileExistsError(f"object already exists: {object_path}")
        uri = uploader.upload(
            path=object_path,
            data=artifact.data,
            content_type="application/octet-stream",
        )
        if not verifier.exists(path=object_path):
            raise RuntimeError(f"upload verification failed for {object_path}")
        return self._service.persist(
            engine,
            batch,
            uri=uri,
            content_hash=artifact.content_hash,
        )

    @staticmethod
    def _object_path(*, horizon: Horizon, hash_prefix: str, time_end: datetime) -> str:
        # Immutable object names preserve append-only dataset history.
        stamp = time_end.strftime("%Y%m%dT%H%M%SZ")
        return f"{horizon}/{hash_prefix}_{stamp}.parquet"
