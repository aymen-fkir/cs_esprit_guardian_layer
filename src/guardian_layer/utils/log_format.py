"""Shared structured log document, used by the Elasticsearch handler and the console."""

import json
import logging
import traceback
from datetime import UTC, datetime
from typing import Any


def record_document(record: logging.LogRecord) -> dict[str, Any]:
    """Build the structured document for one log record."""
    reserved_keys = logging.makeLogRecord({}).__dict__
    context = {
        key: value
        for key, value in record.__dict__.items()
        if key not in reserved_keys and not key.startswith("_")
    }
    document: dict[str, Any] = {
        "@timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
        "level": record.levelname,
        "logger": record.name,
        "message": record.getMessage(),
    }
    if context:
        # Keep a stable mapping type regardless of caller-provided value types.
        document["context"] = json.dumps(context, default=str, sort_keys=True)
    if record.exc_info:
        document["exception"] = "".join(traceback.format_exception(*record.exc_info))
    return document


class JsonFormatter(logging.Formatter):
    """Format each record as a single-line JSON object, with the caller's location.

    The location is console-only: the Elasticsearch document keeps its shape.
    """

    def format(self, record: logging.LogRecord) -> str:
        document = record_document(record)
        document.update(
            module=record.module, function=record.funcName, line=record.lineno
        )
        return json.dumps(
            document,
            default=str,
            sort_keys=True,
            separators=(",", ":"),
        )
