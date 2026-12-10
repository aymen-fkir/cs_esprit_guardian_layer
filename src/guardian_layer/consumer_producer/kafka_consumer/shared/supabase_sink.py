"""Supabase PostgreSQL sink for ``TransformedWindow`` and ``ModelOutput`` rows.

Supports Supabase's least-privilege RBAC roles (``transform_writer`` for
``transformed_windows`` and ``inference_writer`` for ``model_outputs``) as well
as a single unified ``GUARDIAN_DATABASE_URL`` for local/dev runs. All writes
are batched and idempotent (``ON CONFLICT DO NOTHING``) so Flink at-least-once
replays never fail on duplicate window/output keys.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from sqlalchemy import Engine, create_engine, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import SQLAlchemyError

from guardian_layer.storage.models import (
    ModelOutput,
    ProcessedReading,
    TransformedWindow,
)
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

SIGNAL_SUPABASE_SINK_ERROR = "SUPABASE_SINK_ERROR"
ERROR_CODE_SUPABASE_SINK = "E503_SUPABASE_SINK"


class SupabaseSinkError(RuntimeError):
    """Raised when persisting a batch to Supabase fails after retries."""

    def __init__(
        self,
        reason: str,
        *,
        signal: str = SIGNAL_SUPABASE_SINK_ERROR,
        error_code: str = ERROR_CODE_SUPABASE_SINK,
    ) -> None:
        super().__init__(reason)
        self.signal = signal
        self.reason = reason
        self.error_code = error_code


@dataclass(frozen=True, slots=True)
class TransformedWindowRecord:
    """One sensor's transformed 20 s window ready for ``transformed_windows``."""

    sensor_id: str
    window_start: datetime
    window_end: datetime
    features: dict[str, Any]


@dataclass(frozen=True, slots=True)
class ModelOutputRecord:
    """One sensor's inference verdict ready for ``model_outputs``."""

    transformed_window_id: int
    sensor_id: str
    window_end: datetime
    score: float
    is_anomaly: bool
    model_name: str
    model_version: str
    mlflow_run_id: str


def normalize_database_url(url: str) -> str:
    """Use psycopg3 when a plain ``postgresql://`` URL is provided."""
    cleaned = url.strip()
    if cleaned.startswith("postgres://"):
        return "postgresql+psycopg://" + cleaned[len("postgres://") :]
    if cleaned.startswith("postgresql://"):
        return "postgresql+psycopg://" + cleaned[len("postgresql://") :]
    return cleaned


def build_supabase_engine(database_url: str) -> Engine:
    """Build a pooled SQLAlchemy engine compatible with Supabase's pooler."""
    normalized = normalize_database_url(database_url)
    connect_args: dict[str, Any] = {}
    if normalized.startswith("postgresql+psycopg://"):
        # Disable psycopg3 server-side prepared statements for Supabase
        # transaction-mode pooling (port 6543); safe on session mode too.
        connect_args["prepare_threshold"] = None
    return create_engine(
        normalized,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


def _conflict_insert(
    engine: Engine,
    model: type[ProcessedReading] | type[TransformedWindow] | type[ModelOutput],
):
    dialect = engine.dialect.name
    if dialect == "postgresql":
        return pg_insert(model)
    if dialect == "sqlite":
        return sqlite_insert(model)
    raise ValueError(f"Unsupported SQL dialect for idempotent insert: {dialect}")


def _local_postgres_url_from_env() -> str | None:
    """Build a local PostgreSQL URL from POSTGRES_* env vars + Docker secret file."""
    host = os.getenv("POSTGRES_HOST", "").strip()
    pw_file = os.getenv("POSTGRES_PASSWORD_FILE", "").strip()
    if not host or not pw_file:
        return None
    path = Path(pw_file)
    if not path.is_file():
        return None
    password = path.read_text(encoding="utf-8").strip()
    if not password:
        return None
    user = os.getenv("POSTGRES_USER", "guardian").strip() or "guardian"
    port = os.getenv("POSTGRES_PORT", "5432").strip() or "5432"
    db = os.getenv("POSTGRES_DB", "guardian").strip() or "guardian"
    return (
        f"postgresql+psycopg://{quote_plus(user)}:{quote_plus(password)}"
        f"@{host}:{port}/{quote_plus(db)}"
    )


class SupabaseInferenceSink:
    """Batched, idempotent sink for ``TransformedWindow`` and ``ModelOutput``."""

    def __init__(
        self,
        *,
        transform_database_url: str | None = None,
        inference_database_url: str | None = None,
        transform_engine: Engine | None = None,
        inference_engine: Engine | None = None,
        retries: int = 3,
        backoff_s: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._retries = retries
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._owned_engines: list[Engine] = []

        if transform_engine is not None or inference_engine is not None:
            self._transform_engine = transform_engine or inference_engine
            self._inference_engine = inference_engine or transform_engine
            return

        fallback = (
            os.getenv("GUARDIAN_DATABASE_URL", "").strip()
            or _local_postgres_url_from_env()
        )
        resolved_transform = (
            transform_database_url.strip()
            if transform_database_url and transform_database_url.strip()
            else os.getenv("TRANSFORM_DATABASE_URL", "").strip() or fallback
        )
        resolved_inference = (
            inference_database_url.strip()
            if inference_database_url and inference_database_url.strip()
            else os.getenv("INFERENCE_DATABASE_URL", "").strip() or fallback
        )

        self._transform_engine: Engine | None = None
        self._inference_engine: Engine | None = None

        if resolved_transform:
            self._transform_engine = build_supabase_engine(resolved_transform)
            self._owned_engines.append(self._transform_engine)
        if resolved_inference:
            if (
                resolved_inference == resolved_transform
                and self._transform_engine is not None
            ):
                self._inference_engine = self._transform_engine
            else:
                self._inference_engine = build_supabase_engine(resolved_inference)
                self._owned_engines.append(self._inference_engine)

    @property
    def enabled(self) -> bool:
        return self._transform_engine is not None or self._inference_engine is not None

    def close(self) -> None:
        for engine in self._owned_engines:
            engine.dispose()
        self._owned_engines.clear()

    def _run_with_retries(self, table: str, operation: Callable[[], Any]) -> Any:
        attempts = self._retries + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return operation()
            except SQLAlchemyError as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    break
                delay = self._backoff_s * (2**attempt)
                logger.warning(
                    "Supabase write failed; retrying",
                    table=table,
                    attempt=attempt + 1,
                    max_attempts=attempts,
                    delay_s=delay,
                    error=str(exc),
                )
                self._sleep(delay)
        raise SupabaseSinkError(
            f"Supabase write to {table} failed after {attempts} attempts: "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error

    def persist_transformed_windows(
        self,
        records: Sequence[TransformedWindowRecord],
    ) -> dict[str, int]:
        """Batch-insert ``TransformedWindow`` rows and return ``sensor_id -> id``.

        Uses ``ON CONFLICT (sensor_id, window_end) DO NOTHING`` followed by a
        ``SELECT`` so retries and checkpoint replays still resolve every FK ID.
        """
        if not records or self._transform_engine is None:
            return {}

        engine = self._transform_engine
        payloads: list[Mapping[str, Any]] = [
            {
                "sensor_id": rec.sensor_id,
                "window_start": rec.window_start,
                "window_end": rec.window_end,
                "features": rec.features,
            }
            for rec in records
        ]
        window_end = records[0].window_end
        sensor_ids = [rec.sensor_id for rec in records]

        def _execute() -> dict[str, int]:
            stmt = _conflict_insert(engine, TransformedWindow).on_conflict_do_nothing(
                index_elements=["sensor_id", "window_end"]
            )
            lookup = select(TransformedWindow.sensor_id, TransformedWindow.id).where(
                TransformedWindow.window_end == window_end,
                TransformedWindow.sensor_id.in_(sensor_ids),
            )
            with engine.begin() as conn:
                conn.execute(stmt, payloads)
                rows = conn.execute(lookup).all()
            return {str(sensor_id): int(row_id) for sensor_id, row_id in rows}

        id_map = self._run_with_retries(TransformedWindow.__tablename__, _execute)
        logger.info(
            "Persisted transformed windows to Supabase",
            table=TransformedWindow.__tablename__,
            rows=len(records),
            resolved_ids=len(id_map),
        )
        return id_map

    def persist_model_outputs(
        self,
        records: Sequence[ModelOutputRecord],
    ) -> int:
        """Batch-insert ``ModelOutput`` rows with idempotent conflict handling."""
        if not records or self._inference_engine is None:
            return 0

        engine = self._inference_engine
        payloads: list[Mapping[str, Any]] = [
            {
                "transformed_window_id": rec.transformed_window_id,
                "sensor_id": rec.sensor_id,
                "window_end": rec.window_end,
                "score": rec.score,
                "is_anomaly": rec.is_anomaly,
                "model_name": rec.model_name,
                "model_version": rec.model_version,
                "mlflow_run_id": rec.mlflow_run_id,
            }
            for rec in records
        ]

        def _execute() -> int:
            stmt = _conflict_insert(engine, ModelOutput).on_conflict_do_nothing(
                index_elements=[
                    "transformed_window_id",
                    "model_name",
                    "model_version",
                ]
            )
            with engine.begin() as conn:
                conn.execute(stmt, payloads)
            return len(payloads)

        count = self._run_with_retries(ModelOutput.__tablename__, _execute)
        logger.info(
            "Persisted model outputs to Supabase",
            table=ModelOutput.__tablename__,
            rows=count,
        )
        return count


@dataclass(frozen=True, slots=True)
class ProcessedReadingRecord:
    """One validated, transformed ``Sensor`` ready for ``processed_readings``."""

    reading_id: str | None
    sensor_id: str
    cluster_id: str | None
    timestamp: datetime
    value: float
    unit: str
    sensor_metadata: dict[str, Any] | None = None
    quality_flags: list[str] | None = None


class SupabaseProcessedSink:
    """Batched, idempotent sink for ``ProcessedReading`` rows (Postgres or Supabase).

    URL resolution priority:
    1. Explicit ``database_url`` argument
    2. ``PROCESSED_DATABASE_URL`` environment variable
    3. ``GUARDIAN_DATABASE_URL`` environment variable
    4. Local PostgreSQL fallback from ``POSTGRES_HOST`` + ``POSTGRES_PASSWORD_FILE``
    """

    def __init__(
        self,
        *,
        database_url: str | None = None,
        engine: Engine | None = None,
        retries: int = 3,
        backoff_s: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._retries = retries
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._owned_engines: list[Engine] = []

        if engine is not None:
            self._engine: Engine | None = engine
            return

        resolved = (
            database_url.strip()
            if database_url and database_url.strip()
            else os.getenv("PROCESSED_DATABASE_URL", "").strip()
            or os.getenv("GUARDIAN_DATABASE_URL", "").strip()
            or _local_postgres_url_from_env()
        )
        self._engine = None
        if resolved:
            self._engine = build_supabase_engine(resolved)
            self._owned_engines.append(self._engine)

    @property
    def enabled(self) -> bool:
        return self._engine is not None

    def close(self) -> None:
        for engine in self._owned_engines:
            engine.dispose()
        self._owned_engines.clear()

    def _run_with_retries(self, table: str, operation: Callable[[], Any]) -> Any:
        attempts = self._retries + 1
        last_error: Exception | None = None
        for attempt in range(attempts):
            try:
                return operation()
            except SQLAlchemyError as exc:
                last_error = exc
                if attempt + 1 >= attempts:
                    break
                delay = self._backoff_s * (2**attempt)
                logger.warning(
                    "Database write failed; retrying",
                    table=table,
                    attempt=attempt + 1,
                    max_attempts=attempts,
                    delay_s=delay,
                    error=str(exc),
                )
                self._sleep(delay)
        raise SupabaseSinkError(
            f"Database write to {table} failed after {attempts} attempts: "
            f"{type(last_error).__name__}: {last_error}"
        ) from last_error

    def persist_processed_readings(
        self,
        records: Sequence[ProcessedReadingRecord],
    ) -> int:
        """Batch-insert ``ProcessedReading`` rows preserving ``reading_id`` verbatim."""
        if not records or self._engine is None:
            return 0

        engine = self._engine
        payloads: list[Mapping[str, Any]] = [
            {
                "reading_id": rec.reading_id,
                "sensor_id": rec.sensor_id,
                "cluster_id": rec.cluster_id,
                "timestamp": rec.timestamp,
                "value": rec.value,
                "unit": rec.unit,
                "metadata": rec.sensor_metadata,
                "quality_flags": rec.quality_flags,
            }
            for rec in records
        ]

        def _execute() -> int:
            stmt = _conflict_insert(engine, ProcessedReading).on_conflict_do_nothing(
                index_elements=["reading_id"]
            )
            with engine.begin() as conn:
                conn.execute(stmt, payloads)
            return len(payloads)

        count = self._run_with_retries(ProcessedReading.__tablename__, _execute)
        logger.info(
            "Persisted processed readings to database",
            table=ProcessedReading.__tablename__,
            rows=count,
        )
        return count
