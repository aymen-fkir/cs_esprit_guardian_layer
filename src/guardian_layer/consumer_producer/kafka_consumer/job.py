"""Sensor-validation PyFlink job (``sensor-validation-pipeline``)."""

from __future__ import annotations

import json
import os

from pyflink.common import Types, WatermarkStrategy
from pyflink.datastream import StreamExecutionEnvironment

from guardian_layer.consumer_producer.kafka_consumer.jobs.sensor_validation import (
    DEVICE_METADATA,
    REJECTED,
    DecryptJwe,
    DeviceEnrichment,
    EncryptJwe,
    EnrichAndTransform,
    ParseJson,
    PersistProcessedReadings,
    VerifySignature,
    env_flag,
    metadata_source,
    raw_source,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
    DLQ_TOPIC,
    VALIDATED_TOPIC,
    kafka_sink,
)

# Fail closed: JWE decryption and output encryption activate only in prod;
# per-device signature verification is currently disabled unless explicitly enabled.
ENVIRONMENT = os.getenv("ENVIRONMENT", "prod").strip().lower()
JWE_DECRYPT = env_flag("JWE_DECRYPT", default=True)
JWE_PEER = os.getenv("JWE_PEER", "twin").strip().lower()
JWE_ENCRYPT_OUTPUT = env_flag("JWE_ENCRYPT_OUTPUT", default=True)
JWE_OUTPUT_PEER = os.getenv("JWE_OUTPUT_PEER", "guardian").strip().lower()
SIGNATURE_VERIFY = env_flag("SIGNATURE_VERIFY", default=False)
TRANSFORMER_NAME = os.getenv("TRANSFORMER_NAME", "twin_v1")
PARALLELISM = int(os.getenv("PARALLELISM", "6"))  # <= partitions of sensors.raw
INPUT_TOPIC = os.getenv("KAFKA_INPUT_TOPIC", "telemetry-ingest")
METADATA_TOPIC = os.getenv("KAFKA_METADATA_TOPIC", "devices-metadata")
GROUP_ID = os.getenv("KAFKA_GROUP_ID", "guardian-processor")
PROCESSED_DATABASE_URL = (
    os.getenv("PROCESSED_DATABASE_URL", "").strip()
    or os.getenv("GUARDIAN_DATABASE_URL", "").strip()
    or None
)
PROCESSED_SINK_BATCH_SIZE = int(os.getenv("PROCESSED_SINK_BATCH_SIZE", "200"))
PROCESSED_SINK_FLUSH_INTERVAL_MS = int(
    os.getenv("PROCESSED_SINK_FLUSH_INTERVAL_MS", "1000")
)
DB_RETRIES = int(os.getenv("SUPABASE_SINK_RETRIES", "3"))
DB_BACKOFF_S = float(os.getenv("SUPABASE_SINK_BACKOFF_S", "0.5"))


def main() -> None:
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(PARALLELISM)
    env.enable_checkpointing(30_000)

    raw = env.from_source(
        source=raw_source(topic=INPUT_TOPIC, group_id=GROUP_ID),
        watermark_strategy=WatermarkStrategy.no_watermarks(),
        source_name="sensors-raw",
    )

    metadata_raw = env.from_source(
        source=metadata_source(topic=METADATA_TOPIC, group_id=GROUP_ID),
        watermark_strategy=WatermarkStrategy.no_watermarks(),
        source_name="device-metadata",
    )

    # Every stream that can emit REJECTED gets collected here
    rejected_streams = []

    # 1. Verify JWE encryption & decrypt (active only when ENVIRONMENT=prod)
    if ENVIRONMENT == "prod" and JWE_DECRYPT:
        decrypted = raw.process(
            DecryptJwe(
                peer=JWE_PEER,
                environment=ENVIRONMENT,
                decrypt_enabled=JWE_DECRYPT,
            ),
            output_type=Types.STRING(),
        )
        rejected_streams.append(decrypted.get_side_output(REJECTED))
    else:
        decrypted = raw

    # 2. Parse (always): bad JSON / missing device_id -> DLQ, never a crash
    parsed = decrypted.process(ParseJson(), output_type=Types.STRING())
    rejected_streams.append(parsed.get_side_output(REJECTED))

    # 3. Verify signatures (disabled by default unless SIGNATURE_VERIFY=true)
    if SIGNATURE_VERIFY:
        verified = parsed.process(VerifySignature(), output_type=Types.STRING())
        rejected_streams.append(verified.get_side_output(REJECTED))
    else:
        verified = parsed

    # 4. Broadcast device metadata and attach it to events
    metadata_broadcast = metadata_raw.broadcast(DEVICE_METADATA)

    keyed_events = verified.key_by(
        lambda value: json.loads(value)["device_id"],
        key_type=Types.STRING(),
    )

    enriched = keyed_events.connect(metadata_broadcast).process(
        DeviceEnrichment(),
        output_type=Types.STRING(),
    )

    # 5. Transform & validate the Sensor model once using TRANSFORMER_NAME
    sensors = enriched.process(
        EnrichAndTransform(TRANSFORMER_NAME),
        output_type=Types.STRING(),
    )
    rejected_streams.append(sensors.get_side_output(REJECTED))

    # 5b. Persist transformed Sensor readings directly to processed_readings
    processed_sink_errors = sensors.key_by(
        lambda value: json.loads(value)["sensor_id"],
        key_type=Types.STRING(),
    ).process(
        PersistProcessedReadings(
            database_url=PROCESSED_DATABASE_URL,
            batch_size=PROCESSED_SINK_BATCH_SIZE,
            flush_interval_ms=PROCESSED_SINK_FLUSH_INTERVAL_MS,
            retries=DB_RETRIES,
            backoff_s=DB_BACKOFF_S,
        ),
        output_type=Types.STRING(),
    )
    rejected_streams.append(processed_sink_errors)

    # 6. Encrypt validated telemetry for internal Guardian consumers in prod
    if ENVIRONMENT == "prod" and JWE_ENCRYPT_OUTPUT:
        outbound = sensors.process(
            EncryptJwe(
                peer=JWE_OUTPUT_PEER,
                environment=ENVIRONMENT,
                encrypt_enabled=JWE_ENCRYPT_OUTPUT,
            ),
            output_type=Types.STRING(),
        )
    else:
        outbound = sensors

    rejected = rejected_streams[0].union(*rejected_streams[1:])

    outbound.sink_to(kafka_sink(VALIDATED_TOPIC))
    rejected.sink_to(kafka_sink(DLQ_TOPIC))

    env.execute("sensor-validation-pipeline")


if __name__ == "__main__":
    main()
