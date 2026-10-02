"""Connection setup, schema creation, and batched writes."""

import os
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Engine, create_engine, insert
from sqlalchemy.orm import Session

from guardian_layer.storage.models import Base


def parse_iso_timestamp(value: str) -> datetime:
    """Parse an ISO 8601 timestamp with an explicit offset and normalize to UTC."""
    if not isinstance(value, str):
        raise TypeError("timestamp must be an ISO 8601 string")
    try:
        timestamp = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("timestamp must be an ISO 8601 string") from exc
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("timestamp must include a timezone offset")
    return timestamp.astimezone(UTC)


def make_engine(database_url: str | None = None) -> Engine:
    """Build a pooled SQLAlchemy engine for the configured PostgreSQL database."""
    url = database_url or os.getenv("GUARDIAN_DATABASE_URL")
    if not url:
        raise ValueError("GUARDIAN_DATABASE_URL is required")
    return create_engine(url, pool_pre_ping=True)


def create_schema(engine: Engine) -> None:
    """Create the four stage tables on a new database."""
    Base.metadata.create_all(engine)


def insert_batch(
    engine: Engine,
    model: type[Base],
    rows: Sequence[Mapping[str, Any]],
) -> int:
    """Insert one batch in one transaction instead of committing each reading."""
    if model not in Base.__subclasses__():
        raise ValueError("model must be a Guardian storage model")
    if not rows:
        return 0
    with Session(engine) as session, session.begin():
        session.execute(insert(model), [dict(row) for row in rows])
    return len(rows)


def init_db() -> None:
    """Command-line entry point for initializing the configured database."""
    engine = make_engine()
    try:
        create_schema(engine)
    finally:
        engine.dispose()
