"""Flink pipeline wiring and entrypoint for validated telemetry ingestion."""

from __future__ import annotations

import os

from pyflink.common import Time, Types

from guardian_layer.consumer_producer.kafka_consumer.jobs.sensor_validation import (
    DecryptJwe,
    EncryptJwe,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.async_compat import (
    HAS_ASYNC_DATA_STREAM,
    AsyncDataStream,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import REJECTED

from ..constants import INFLUX_BATCH_TYPE
from ..helpers.kafka_source import discarding_sink
from ..helpers.line_protocol import shard_for_line
from ..operators.async_writer import InfluxAsyncWriter
from ..operators.batcher import InfluxBatcher
from ..operators.process_adapter import InfluxAsyncProcessAdapter
from ..operators.validator import ValidateValidatedReading


def attach_async_influx_writer(
    batches,
    writer: InfluxAsyncWriter,
    *,
    timeout_s: float = 60.0,
    capacity: int = 16,
):
    """Attach InfluxDB batch writes via PyFlink Async I/O when available."""
    if HAS_ASYNC_DATA_STREAM and AsyncDataStream is not None:
        return AsyncDataStream.unordered_wait(
            data_stream=batches,
            async_function=writer,
            timeout=Time.milliseconds(int(timeout_s * 1000)),
            capacity=capacity,
            output_type=Types.STRING(),
        )
    return batches.process(
        InfluxAsyncProcessAdapter(writer, timeout_s=timeout_s),
        output_type=Types.STRING(),
    )


def build_pipeline(
    flink,
    stream,
    *,
    dlq_sink=None,
    writer: InfluxAsyncWriter | None = None,
    batch_size: int | None = None,
    flush_interval_ms: int | None = None,
    num_shards: int | None = None,
    async_capacity: int | None = None,
    async_timeout_s: float | None = None,
    environment: str | None = None,
    jwe_decrypt: bool = False,
    jwe_peer: str = "guardian",
    jwe_encrypt_dlq: bool = False,
    jwe_output_peer: str = "guardian",
    vault_secrets_dir: str | None = None,
):
    """Attach JWE decrypt, validation, checkpointed micro-batching, async InfluxDB
    writes (gzipped), and DLQ routing for both bad inputs and failed batches.
    """
    rejected_streams = []
    resolved_env = (
        (environment if environment is not None else os.getenv("ENVIRONMENT", "prod"))
        .strip()
        .lower()
    )
    if resolved_env == "prod" and jwe_decrypt:
        decrypted = stream.process(
            DecryptJwe(
                vault_secrets_dir=vault_secrets_dir,
                peer=jwe_peer,
                environment=resolved_env,
                decrypt_enabled=True,
            ),
            output_type=Types.STRING(),
        )
        rejected_streams.append(decrypted.get_side_output(REJECTED))
    else:
        decrypted = stream

    valid = decrypted.process(ValidateValidatedReading(), output_type=Types.STRING())
    rejected_streams.append(valid.get_side_output(REJECTED))

    resolved_shards = (
        num_shards
        if num_shards is not None
        else max(1, int(os.getenv("PARALLELISM", "6")))
    )
    batches = valid.key_by(
        lambda line: shard_for_line(line, resolved_shards),
        key_type=Types.STRING(),
    ).process(
        InfluxBatcher(
            batch_size=batch_size,
            flush_interval_ms=flush_interval_ms,
        ),
        output_type=INFLUX_BATCH_TYPE,
    )

    resolved_capacity = (
        async_capacity
        if async_capacity is not None
        else int(os.getenv("INFLUXDB_ASYNC_CAPACITY", "16"))
    )
    resolved_timeout_s = (
        async_timeout_s
        if async_timeout_s is not None
        else float(os.getenv("INFLUXDB_ASYNC_TIMEOUT_SECONDS", "60"))
    )
    write_failures = attach_async_influx_writer(
        batches,
        writer or InfluxAsyncWriter(),
        timeout_s=resolved_timeout_s,
        capacity=resolved_capacity,
    )
    rejected_streams.append(write_failures)

    rejected = (
        rejected_streams[0].union(*rejected_streams[1:])
        if len(rejected_streams) > 1
        else rejected_streams[0]
    )
    if resolved_env == "prod" and jwe_encrypt_dlq:
        outbound_dlq = rejected.process(
            EncryptJwe(
                vault_secrets_dir=vault_secrets_dir,
                peer=jwe_output_peer,
                environment=resolved_env,
                encrypt_enabled=True,
            ),
            output_type=Types.STRING(),
        )
    else:
        outbound_dlq = rejected
    if dlq_sink is not None:
        outbound_dlq.sink_to(dlq_sink)
    else:
        outbound_dlq.sink_to(discarding_sink())
