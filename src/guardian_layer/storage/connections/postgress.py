from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from typing import TypeVar
from uuid import uuid4

from psycopg import sql
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool
from pydantic import BaseModel

from guardian_layer.utils.schema import (
    Ack,
    Anomalies,
    Component,
    Sensor,
    SensorSummary,
    Status,
    Verdict,
)

T = TypeVar("T", Sensor, SensorSummary, Verdict)


class Postgress:
    """Manage PostgreSQL CRUD operations for sensor-related models."""

    TABLES = {
        Sensor: "sensors",
        SensorSummary: "sensor_summaries",
        Verdict: "verdicts",
    }

    def __init__(self, connection_string: str) -> None:
        """Initialize the PostgreSQL connection pool."""
        self.pool = ConnectionPool(
            conninfo=connection_string,
            min_size=1,
            max_size=10,
            open=True,
        )

    def _ack(self, status: Status, detail: str) -> Ack:
        """Create an acknowledgment for a database operation."""
        return Ack(
            id=str(uuid4()),
            detail=detail,
            status=status,
            sender=Component.BUFFER,
            receiver=Component.BUFFER,
        )

    def _get_table(self, model_type: type) -> str | None:
        """Retrieve the PostgreSQL table associated with a model."""
        return self.TABLES.get(model_type)

    def _serialize(self, data: T) -> dict | None:
        """Convert a supported model into a JSON-compatible dictionary."""
        if isinstance(data, BaseModel):
            return data.model_dump(mode="json")

        if is_dataclass(data) and not isinstance(data, type):
            return json.loads(json.dumps(asdict(data), default=str))

        return None

    def _deserialize(
        self,
        model_type: type[T],
        data: dict,
    ) -> T | None:
        """Reconstruct a model instance from stored JSON data."""
        try:
            if issubclass(model_type, BaseModel):
                return model_type.model_validate(data)

            if model_type is Verdict:
                data = data.copy()

                # Restore the anomaly enum from its stored string.
                if data["label"] is not None:
                    data["label"] = Anomalies(data["label"])

            return model_type(**data)

        except (ValueError, TypeError, KeyError):
            return None

    def create(self, data: T) -> Ack | int:
        """Insert a new record into the corresponding database table."""
        table = self._get_table(type(data))
        payload = self._serialize(data)

        if table is None or payload is None:
            return self._ack(
                Status.FAILED,
                "Unsupported data type",
            )

        try:
            with self.pool.connection() as conn:
                with conn.cursor() as cursor:
                    # Safely insert the table identifier into SQL.
                    cursor.execute(
                        sql.SQL("""
                        INSERT INTO {} (data)
                        VALUES (%s)
                        RETURNING id
                        """).format(sql.Identifier(table)),
                        (Jsonb(payload),),
                    )

                    row = cursor.fetchone()

                    if row is None:
                        return self._ack(
                            Status.FAILED,
                            "Insert returned no ID",
                        )

                    return row[0]

        except Exception as exc:
            return self._ack(Status.FAILED, str(exc))

    def get(
        self,
        model_type: type[T],
        record_id: int,
    ) -> Ack | T:
        """Retrieve a database record by its primary key."""
        table = self._get_table(model_type)

        if table is None:
            return self._ack(
                Status.FAILED,
                "Unsupported model type",
            )

        try:
            with self.pool.connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        sql.SQL("""
                        SELECT data
                        FROM {}
                        WHERE id = %s
                        """).format(sql.Identifier(table)),
                        (record_id,),
                    )

                    row = cursor.fetchone()

                    if row is None:
                        return self._ack(
                            Status.FAILED,
                            "Record not found",
                        )

                    # Reconstruct the expected model from JSONB.
                    result = self._deserialize(
                        model_type,
                        row[0],
                    )

                    if result is None:
                        return self._ack(
                            Status.FAILED,
                            "Deserialization failed",
                        )

                    return result

        except Exception as exc:
            return self._ack(Status.FAILED, str(exc))

    def update(self, record_id: int, data: T) -> Ack:
        """Update an existing database record."""
        table = self._get_table(type(data))
        payload = self._serialize(data)

        if table is None or payload is None:
            return self._ack(
                Status.FAILED,
                "Unsupported data type",
            )

        try:
            with self.pool.connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        sql.SQL("""
                        UPDATE {}
                        SET data = %s
                        WHERE id = %s
                        """).format(sql.Identifier(table)),
                        (Jsonb(payload), record_id),
                    )

                    # No rows affected means the record was not found.
                    if cursor.rowcount == 0:
                        return self._ack(
                            Status.FAILED,
                            "Record not found",
                        )

                    return self._ack(
                        Status.SUCCESS,
                        "Record updated successfully",
                    )

        except Exception as exc:
            return self._ack(Status.FAILED, str(exc))

    def delete(
        self,
        model_type: type[T],
        record_id: int,
    ) -> Ack:
        """Delete a database record by its primary key."""
        table = self._get_table(model_type)

        if table is None:
            return self._ack(
                Status.FAILED,
                "Unsupported model type",
            )

        try:
            with self.pool.connection() as conn:
                with conn.cursor() as cursor:
                    cursor.execute(
                        sql.SQL("""
                        DELETE FROM {}
                        WHERE id = %s
                        """).format(sql.Identifier(table)),
                        (record_id,),
                    )

                    if cursor.rowcount == 0:
                        return self._ack(
                            Status.FAILED,
                            "Record not found",
                        )

                    return self._ack(
                        Status.SUCCESS,
                        "Record deleted successfully",
                    )

        except Exception as exc:
            return self._ack(Status.FAILED, str(exc))

    def close(self) -> Ack:
        """Close the PostgreSQL connection pool."""
        try:
            self.pool.close()

            return self._ack(
                Status.SUCCESS,
                "Connection pool closed",
            )

        except Exception as exc:
            return self._ack(Status.FAILED, str(exc))
