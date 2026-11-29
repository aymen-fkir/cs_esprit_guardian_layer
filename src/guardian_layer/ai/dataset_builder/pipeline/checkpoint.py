"""Load/upsert build cursor and artifact metadata."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from guardian_layer.ai.dataset_builder.schema import Checkpoint
from guardian_layer.storage.models import DatasetBuildArtifact, DatasetBuildCheckpoint


class CheckpointStore:
    """Persists per-horizon cursors and successful build artifacts."""

    def load(self, engine: Engine, horizon: str) -> Checkpoint:
        with Session(engine) as session:
            row = session.scalars(
                select(DatasetBuildCheckpoint).where(
                    DatasetBuildCheckpoint.horizon == horizon
                )
            ).first()
            if row is None:
                return Checkpoint(horizon=horizon, last_window_end=None, last_id=None)
            return Checkpoint(
                horizon=row.horizon,
                last_window_end=row.last_window_end,
                last_id=row.last_id,
            )

    def save(
        self,
        engine: Engine,
        *,
        horizon: str,
        last_window_end: datetime,
        last_id: int,
    ) -> None:
        now = datetime.now(UTC)
        with Session(engine) as session:
            row = session.scalars(
                select(DatasetBuildCheckpoint).where(
                    DatasetBuildCheckpoint.horizon == horizon
                )
            ).first()
            if row is None:
                session.add(
                    DatasetBuildCheckpoint(
                        horizon=horizon,
                        last_window_end=last_window_end,
                        last_id=last_id,
                        updated_at=now,
                    )
                )
            else:
                row.last_window_end = last_window_end
                row.last_id = last_id
                row.updated_at = now
            session.commit()

    def save_artifact(
        self,
        engine: Engine,
        *,
        uri: str,
        content_hash: str,
        horizon: str,
        feature_schema: list[str],
        label_model: str,
        label_model_version: str,
        row_counts_split: dict[str, int],
        row_counts_class: dict[str, int],
        time_start: datetime,
        time_end: datetime,
    ) -> int:
        with Session(engine) as session:
            artifact = DatasetBuildArtifact(
                uri=uri,
                content_hash=content_hash,
                horizon=horizon,
                feature_schema=feature_schema,
                label_model=label_model,
                label_model_version=label_model_version,
                row_counts_split=row_counts_split,
                row_counts_class=row_counts_class,
                time_start=time_start,
                time_end=time_end,
            )
            session.add(artifact)
            session.commit()
            session.refresh(artifact)
            return int(artifact.id)
