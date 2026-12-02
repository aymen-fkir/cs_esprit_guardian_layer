"""Shared dead-letter queue (DLQ) helpers for PyFlink jobs."""

import json
from datetime import UTC, datetime
from typing import Any

from pyflink.common import Types
from pyflink.datastream.output_tag import OutputTag

REJECTED = OutputTag("rejected", Types.STRING())


def reject(code: str, detail: str, raw: Any) -> str:
    """Serialize a DLQ rejection envelope as JSON."""
    return json.dumps(
        {
            "error_code": code,
            "detail": detail,
            "raw": raw,
            "failed_at": datetime.now(UTC).isoformat(),
        },
        default=str,
    )
