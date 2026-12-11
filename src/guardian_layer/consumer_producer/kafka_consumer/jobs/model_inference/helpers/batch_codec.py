"""Serialization helpers for ``BATCH_RECORD_TYPE`` Flink rows."""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
from pyflink.common import Row

from ..constants import Float32Array
from ..schema import FeatureBatch


def encode_batch_row(
    cluster_id: str,
    batch: FeatureBatch,
    *,
    window_start: datetime,
    window_end: datetime,
) -> Row:
    """Serialize a ``FeatureBatch`` into a ``BATCH_RECORD_TYPE`` Flink ``Row``."""
    raw = np.ascontiguousarray(batch.matrix, dtype="<f4").tobytes()
    return Row(
        cluster_id,
        window_start.astimezone(UTC).isoformat(),
        window_end.astimezone(UTC).isoformat(),
        json.dumps(list(batch.sensor_ids)),
        json.dumps(list(batch.sample_counts)),
        json.dumps(list(batch.sensor_metadata)),
        base64.b64encode(raw).decode("ascii"),
    )


def decode_batch_row(
    row: Row, num_features: int
) -> tuple[
    str,
    datetime,
    datetime,
    tuple[str, ...],
    tuple[float, ...],
    tuple[dict[str, Any], ...],
    Float32Array,
]:
    """Deserialize a ``BATCH_RECORD_TYPE`` Flink ``Row`` back into a batch."""
    cluster_id = cast(str, row[0])
    window_start = datetime.fromisoformat(cast(str, row[1])).astimezone(UTC)
    window_end = datetime.fromisoformat(cast(str, row[2])).astimezone(UTC)
    sensor_ids = tuple(json.loads(cast(str, row[3])))
    sample_counts = tuple(float(c) for c in json.loads(cast(str, row[4])))
    sensor_metadata = tuple(json.loads(cast(str, row[5])))
    raw = base64.b64decode(cast(str, row[6]))
    matrix = (
        np.frombuffer(raw, dtype="<f4")
        .reshape(len(sensor_ids), num_features)
        .astype(np.float32)
    )
    return (
        cluster_id,
        window_start,
        window_end,
        sensor_ids,
        sample_counts,
        sensor_metadata,
        matrix,
    )
