"""Flink pipeline wiring and entrypoint for validated telemetry ingestion."""

from __future__ import annotations

import os

from pyflink.common import Time, Types

from guardian_layer.consumer_producer.kafka_consumer.jobs.functions import DecryptJwe
from guardian_layer.consumer_producer.kafka_consumer.shared.async_compat import (
    HAS_ASYNC_DATA_STREAM,
    AsyncDataStream,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import REJECTED

from ..constants import INFLUX_BATCH_TYPE
from ..helpers.env import env_flag
from ..helpers.kafka_source import discarding_sink, validated_source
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
    if dlq_sink is not None:
        rejected.sink_to(dlq_sink)
    else:
        rejected.sink_to(discarding_sink())


def main():
    from pyflink.common import WatermarkStrategy
    from pyflink.datastream import StreamExecutionEnvironment

    from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
        DLQ_TOPIC,
        kafka_sink,
    )

    parallelism = int(os.getenv("PARALLELISM", "6"))
    environment = os.getenv("ENVIRONMENT", "prod").strip().lower()
    jwe_decrypt = env_flag("JWE_DECRYPT", default=True)
    jwe_peer = os.getenv("JWE_PEER", "guardian").strip().lower()

    flink = StreamExecutionEnvironment.get_execution_environment()
    flink.set_parallelism(parallelism)
    flink.enable_checkpointing(30_000)

    validated = flink.from_source(
        source=validated_source(),
        watermark_strategy=WatermarkStrategy.no_watermarks(),
        source_name="telemetry-validated-ingestor",
    )
    build_pipeline(
        flink,
        validated,
        dlq_sink=kafka_sink(DLQ_TOPIC),
        num_shards=parallelism,
        environment=environment,
        jwe_decrypt=jwe_decrypt,
        jwe_peer=jwe_peer,
    )
    flink.execute("guardian-processor-raw-ingestor")
