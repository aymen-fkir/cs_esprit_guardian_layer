"""Dead-letter queue (DLQ) record formatting for failed InfluxDB writes."""

from __future__ import annotations

import json
from datetime import UTC, datetime


def influx_dlq_record(
    *,
    signal: str,
    reason: str,
    error_code: str,
    shard: str,
    batch_size: int,
    url: str,
    org: str,
    bucket: str,
    sample_line: str = "",
) -> str:
    """Serialize a failed InfluxDB batch for ``telemetry-dlq`` with signal & reason."""
    return json.dumps(
        {
            "error_code": error_code,
            "signal": signal,
            "reason": reason,
            "detail": reason,
            "raw": {
                "shard": shard,
                "batch_size": batch_size,
                "url": url,
                "org": org,
                "bucket": bucket,
                "sample_line": sample_line,
            },
            "failed_at": datetime.now(UTC).isoformat(),
        },
        default=str,
    )
