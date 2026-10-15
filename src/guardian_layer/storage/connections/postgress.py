import json
from dataclasses import asdict, is_dataclass
from typing import TypeVar

from psycopg import sql
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from guardian_layer.utils.connection import DatabaseConnection
from guardian_layer.utils.schema import (
    Anomalies,
    Sensor,
    SensorSummary,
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

    def __init__(self) -> None:
        """Use the shared PostgreSQL connection manager."""
        self._database = DatabaseConnection()

    @property
    def pool(self):
        """Access the active application-wide connection pool."""
        return self._database.pool

    def _get_table(self, model_type: type) -> str:
        """Retrieve the PostgreSQL table associated with a model."""
        table = self.TABLES.get(model_type)

        if table is None:
            raise ValueError(f"Unsupported model type: {model_type}")

        return table

    def _serialize(self, data: T) -> dict:
        """Convert a supported model into a JSON-compatible dictionary."""
        if isinstance(data, BaseModel):
            return data.model_dump(mode="json")

        if is_dataclass(data) and not isinstance(data, type):
            return json.loads(json.dumps(asdict(data), default=str))

        raise TypeError(f"Unsupported data type: {type(data)}")

    def _deserialize(
        self,
        model_type: type[T],
        data: dict,
    ) -> T:
        """Reconstruct a model instance from stored JSON data."""
        if issubclass(model_type, BaseModel):
            return model_type.model_validate(data)

        if model_type is Verdict:
            data = data.copy()

            if data["label"] is not None:
                data["label"] = Anomalies(data["label"])

        return model_type(**data)

    def create(self, data: T) -> int:
        """Insert a new record into the corresponding database table."""
        table = self._get_table(type(data))
        payload = self._serialize(data)

        with self.pool.connection() as conn:
            with conn.cursor() as cursor:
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
                    raise RuntimeError("Insert returned no ID")

                return row[0]

    def get(
        self,
        model_type: type[T],
        record_id: int,
    ) -> T:
        """Retrieve a database record by its primary key."""
        table = self._get_table(model_type)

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
                    raise LookupError(f"Record {record_id} not found in {table}")

                return self._deserialize(model_type, row[0])

    def update(self, record_id: int, data: T) -> None:
        """Update an existing database record."""
        table = self._get_table(type(data))
        payload = self._serialize(data)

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

                if cursor.rowcount == 0:
                    raise LookupError(f"Record {record_id} not found in {table}")

    def delete(
        self,
        model_type: type[T],
        record_id: int,
    ) -> None:
        """Delete a database record by its primary key."""
        table = self._get_table(model_type)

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
                    raise LookupError(f"Record {record_id} not found in {table}")
