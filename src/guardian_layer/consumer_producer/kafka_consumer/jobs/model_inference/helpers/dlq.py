"""Dead-letter queue (DLQ) formatting for Triton / Supabase inference failures."""

from __future__ import annotations

import json
from datetime import UTC, datetime


def triton_dlq_record(
    *,
    signal: str,
    reason: str,
    error_code: str,
    cluster_id: str,
    model_name: str,
    triton_target: str,
    sensor_ids: tuple[str, ...],
    sample_counts: tuple[float, ...],
) -> str:
    """Serialize a Triton failure for telemetry-dlq with explicit signal and reason."""
    return json.dumps(
        {
            "error_code": error_code,
            "signal": signal,
            "reason": reason,
            "detail": reason,
            "raw": {
                "cluster_id": cluster_id,
                "model_name": model_name,
                "triton_target": triton_target,
                "batch_size": len(sensor_ids),
                "sensor_ids": list(sensor_ids),
                "sample_counts": list(sample_counts),
            },
            "failed_at": datetime.now(UTC).isoformat(),
        },
        default=str,
    )
