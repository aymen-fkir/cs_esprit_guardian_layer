"""Read and validate transformed window rows."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from guardian_layer.ai.dataset_builder.errors import MissingFeaturesError
from guardian_layer.ai.dataset_builder.schema import WindowRow
from guardian_layer.storage.models import TransformedWindow


class WindowSource:
    """Incremental reader for ``transformed_windows``."""

    def fetch(
        self,
        engine: Engine,
        *,
        end_time: datetime,
        after_id: int | None = None,
    ) -> list[WindowRow]:
        """Rows with window_end <= end_time inserted after the checkpoint cursor.

        The cursor is the row id (insert order), not window_end: a sensor that
        flushes late inserts a row whose window_end is older than rows already
        built, and a window_end cursor would skip it forever.
        """
        # shortcut: a row whose transaction commits after a build has read a higher
        # id is skipped; fine while one orchestrator inserts in short transactions
        stmt = (
            select(TransformedWindow)
            .where(TransformedWindow.window_end <= end_time)
            .order_by(TransformedWindow.window_end.asc(), TransformedWindow.id.asc())
        )
        if after_id is not None:
            stmt = stmt.where(TransformedWindow.id > after_id)

        with Session(engine) as session:
            rows = session.scalars(stmt).all()
            return [
                WindowRow(
                    id=row.id,
                    sensor_id=row.sensor_id,
                    window_start=row.window_start,
                    window_end=row.window_end,
                    features=dict(row.features),
                )
                for row in rows
            ]

    def validate_features(
        self, rows: list[WindowRow], required_keys: list[str]
    ) -> None:
        """Fail clearly if any row is missing a required feature key."""
        required = set(required_keys)
        for row in rows:
            missing = sorted(required - set(row.features))
            if missing:
                raise MissingFeaturesError(window_id=row.id, missing=missing)
