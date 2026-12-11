"""Read processed readings (#140's ``processed-data``) for a build."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from guardian_layer.storage.models import ProcessedReading
from guardian_layer.utils.schema import Metadata, Sensor


class ReadingSource:
    """Readings from ``processed_readings`` in a time range, as Sensors."""

    def fetch(
        self,
        engine: Engine,
        *,
        start: datetime | None,
        end: datetime,
    ) -> list[Sensor]:
        """Readings with ``start <= timestamp < end`` (no lower bound when None)."""
        stmt = (
            select(ProcessedReading)
            .where(ProcessedReading.timestamp < end)
            .order_by(ProcessedReading.timestamp.asc(), ProcessedReading.id.asc())
        )
        if start is not None:
            stmt = stmt.where(ProcessedReading.timestamp >= start)
        with Session(engine) as session:
            return [self._sensor(row) for row in session.scalars(stmt)]

    def _sensor(self, row: ProcessedReading) -> Sensor:
        # invalid stored data raises instead of being dropped (#140: no silent drops)
        metadata = (
            Metadata.model_validate(row.sensor_metadata)
            if row.sensor_metadata
            else None
        )
        return Sensor(
            sensor_id=row.sensor_id,
            cluster_id=row.cluster_id or "default",
            value=row.value,
            unit=row.unit,
            timestamp=_utc(row.timestamp),
            reading_id=row.reading_id,
            metadata=metadata,
        )


def _utc(moment: datetime) -> datetime:
    # SQLite returns timestamps without a zone; the column stores UTC
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)
