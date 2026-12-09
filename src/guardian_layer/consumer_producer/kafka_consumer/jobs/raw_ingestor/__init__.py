"""High-throughput validated telemetry ingestion into InfluxDB.

Pipeline stages:
1. Optional JWE decryption (``ENVIRONMENT=prod`` + ``JWE_DECRYPT=true``).
2. ``ValidateValidatedReading``: validates each ``Sensor`` payload once and emits
   its deterministic InfluxDB line-protocol string directly (invalid payloads go
   to ``telemetry-dlq``).
3. ``InfluxBatcher`` (``KeyedProcessFunction`` keyed by deterministic shard):
   buffers line-protocol records in checkpointed Flink keyed state and flushes on
   ``INFLUXDB_BATCH_SIZE`` or ``INFLUXDB_FLUSH_INTERVAL_MS``.
4. ``InfluxAsyncWriter`` (PyFlink ``AsyncFunction`` via ``AsyncDataStream``):
   sends gzip-compressed line-protocol batches concurrently over ``httpx.AsyncClient``
   with exponential backoff retries; failed batches are logged explicitly with
   ``signal`` and ``reason`` and routed to ``telemetry-dlq``.
"""

from ...shared.async_compat import HAS_ASYNC_DATA_STREAM, HAS_ASYNC_FUNCTION
from .client import AsyncInfluxHttpClient
from .constants import (
    ERROR_CODE_INFLUX_TIMEOUT,
    ERROR_CODE_INFLUX_UNREACHABLE,
    ERROR_CODE_INFLUX_WRITE,
    INFLUX_BATCH_TYPE,
    RETRYABLE_HTTP_STATUSES,
    SIGNAL_INFLUX_TIMEOUT,
    SIGNAL_INFLUX_UNREACHABLE,
    SIGNAL_INFLUX_WRITE_ERROR,
)
from .exceptions import InfluxWriteError
from .helpers import (
    discarding_sink,
    env_flag,
    influx_dlq_record,
    reading_to_point,
    shard_for_line,
    validated_source,
)
from .operators import (
    InfluxAsyncProcessAdapter,
    InfluxAsyncWriter,
    InfluxBatcher,
    InfluxDBWriter,
    ValidateValidatedReading,
)
from .pipeline import (
    attach_async_influx_writer,
    build_pipeline,
    main,
)

__all__ = [
    "AsyncInfluxHttpClient",
    "ERROR_CODE_INFLUX_TIMEOUT",
    "ERROR_CODE_INFLUX_UNREACHABLE",
    "ERROR_CODE_INFLUX_WRITE",
    "HAS_ASYNC_DATA_STREAM",
    "HAS_ASYNC_FUNCTION",
    "INFLUX_BATCH_TYPE",
    "InfluxAsyncProcessAdapter",
    "InfluxAsyncWriter",
    "InfluxBatcher",
    "InfluxDBWriter",
    "InfluxWriteError",
    "RETRYABLE_HTTP_STATUSES",
    "SIGNAL_INFLUX_TIMEOUT",
    "SIGNAL_INFLUX_UNREACHABLE",
    "SIGNAL_INFLUX_WRITE_ERROR",
    "ValidateValidatedReading",
    "attach_async_influx_writer",
    "build_pipeline",
    "discarding_sink",
    "env_flag",
    "influx_dlq_record",
    "main",
    "reading_to_point",
    "shard_for_line",
    "validated_source",
]
