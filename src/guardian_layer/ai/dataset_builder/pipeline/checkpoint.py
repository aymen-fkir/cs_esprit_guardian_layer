"""Load/upsert build cursor and artifact metadata."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from guardian_layer.ai.dataset_builder.errors import ConcurrentBuildError
from guardian_layer.ai.dataset_builder.schema import Checkpoint, PreparedBatch
from guardian_layer.storage.models import DatasetBuildArtifact, DatasetBuildCheckpoint


class CheckpointStore:
    """Persists per-horizon cursors and successful build artifacts.

    The cursor is the end of the last window built. Every sensor's window ending
    there is built in the same run, so readings that share a timestamp are never
    split across the cursor.
    """

    def load(self, engine: Engine, horizon: str) -> Checkpoint:
        with Session(engine) as session:
            row = session.scalars(
                select(DatasetBuildCheckpoint).where(
                    DatasetBuildCheckpoint.horizon == horizon
                )
            ).first()
            if row is None:
                return Checkpoint(horizon=horizon, last_window_end=None)
            return Checkpoint(horizon=row.horizon, last_window_end=row.last_window_end)

    def commit_build(
        self,
        engine: Engine,
        batch: PreparedBatch,
        *,
        uri: str,
        content_hash: str,
        row_counts_split: dict[str, int],
        row_counts_class: dict[str, int],
    ) -> int:
        """Save the artifact row and advance the cursor in one transaction.

        Both or neither: an artifact without its checkpoint would be rebuilt and
        recorded twice on the next run. Raises ConcurrentBuildError if another
        build saved since this batch was read; nothing is written then.
        """
        with Session(engine) as session:
            artifact = self._add_artifact(
                session,
                batch,
                uri=uri,
                content_hash=content_hash,
                row_counts_split=row_counts_split,
                row_counts_class=row_counts_class,
            )
            self._advance(
                session,
                horizon=batch.horizon,
                start_window_end=batch.start_window_end,
                last_window_end=batch.time_end,
            )
            try:
                session.commit()
            except IntegrityError as exc:
                # two first-ever builds both inserted the horizon's checkpoint row
                raise ConcurrentBuildError(horizon=batch.horizon) from exc
            return int(artifact.id)

    def _add_artifact(
        self,
        session: Session,
        batch: PreparedBatch,
        *,
        uri: str,
        content_hash: str,
        row_counts_split: dict[str, int],
        row_counts_class: dict[str, int],
    ) -> DatasetBuildArtifact:
        artifact = DatasetBuildArtifact(
            uri=uri,
            content_hash=content_hash,
            horizon=batch.horizon,
            feature_schema=batch.feature_keys,
            label_model=batch.label_model,
            label_model_version=batch.label_model_version,
            row_counts_split=row_counts_split,
            row_counts_class=row_counts_class,
            time_start=batch.time_start,
            time_end=batch.time_end,
        )
        session.add(artifact)
        session.flush()  # assigns the id before commit
        return artifact

    def _advance(
        self,
        session: Session,
        *,
        horizon: str,
        start_window_end: datetime | None,
        last_window_end: datetime,
    ) -> None:
        now = datetime.now(UTC)
        # the row lock makes a second build wait here, then see the moved cursor
        row = session.scalars(
            select(DatasetBuildCheckpoint)
            .where(DatasetBuildCheckpoint.horizon == horizon)
            .with_for_update()
        ).first()
        if (row.last_window_end if row is not None else None) != start_window_end:
            raise ConcurrentBuildError(horizon=horizon)
        if row is None:
            session.add(
                DatasetBuildCheckpoint(
                    horizon=horizon,
                    last_window_end=last_window_end,
                    updated_at=now,
                )
            )
        else:
            row.last_window_end = last_window_end
            row.updated_at = now
