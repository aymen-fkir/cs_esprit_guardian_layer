import json
import os

from pyflink.common import Types, WatermarkStrategy
from pyflink.common.serialization import SimpleStringSchema
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.connectors.kafka import (
    KafkaOffsetResetStrategy,
    KafkaOffsetsInitializer,
    KafkaSource,
)

from guardian_layer.consumer_producer.kafka_consumer.jobs.functions import (
    DEVICE_METADATA,
    REJECTED,
    DecryptJwe,
    DeviceEnrichment,
    EncryptJwe,
    EnrichAndTransform,
    ParseJson,
    VerifySignature,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
    BOOTSTRAP,
    DLQ_TOPIC,
    VALIDATED_TOPIC,
    get_kafka_properties,
    kafka_sink,
)


def _env_flag(name: str, *, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes")


# Fail closed: JWE decryption and output encryption activate only in prod;
# per-device signature verification is currently disabled unless explicitly enabled.
ENVIRONMENT = os.getenv("ENVIRONMENT", "prod").strip().lower()
JWE_DECRYPT = _env_flag("JWE_DECRYPT", default=True)
JWE_PEER = os.getenv("JWE_PEER", "twin").strip().lower()
JWE_ENCRYPT_OUTPUT = _env_flag("JWE_ENCRYPT_OUTPUT", default=True)
JWE_OUTPUT_PEER = os.getenv("JWE_OUTPUT_PEER", "guardian").strip().lower()
SIGNATURE_VERIFY = _env_flag("SIGNATURE_VERIFY", default=False)
TRANSFORMER_NAME = os.getenv("TRANSFORMER_NAME", "twin_v1")
PARALLELISM = int(os.getenv("PARALLELISM", "6"))  # <= partitions of sensors.raw
INPUT_TOPIC = os.getenv("KAFKA_INPUT_TOPIC", "telemetry-ingest")
METADATA_TOPIC = os.getenv("KAFKA_METADATA_TOPIC", "devices-metadata")
GROUP_ID = os.getenv("KAFKA_GROUP_ID", "guardian-processor")


def metadata_source() -> KafkaSource:
    builder = (
        KafkaSource.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_topics(METADATA_TOPIC)
        .set_group_id(f"{GROUP_ID}-metadata")
        .set_starting_offsets(KafkaOffsetsInitializer.earliest())
        .set_value_only_deserializer(SimpleStringSchema())
    )
    for key, value in get_kafka_properties().items():
        builder.set_property(key, value)
    return builder.build()


def raw_source() -> KafkaSource:
    builder = (
        KafkaSource.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_topics(INPUT_TOPIC)
        .set_group_id(f"{GROUP_ID}-raw")
        .set_starting_offsets(
            KafkaOffsetsInitializer.committed_offsets(KafkaOffsetResetStrategy.EARLIEST)
        )
        .set_value_only_deserializer(SimpleStringSchema())
    )
    for key, value in get_kafka_properties().items():
        builder.set_property(key, value)
    return builder.build()


def main():
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(PARALLELISM)
    env.enable_checkpointing(30_000)

    raw = env.from_source(
        source=raw_source(),
        watermark_strategy=WatermarkStrategy.no_watermarks(),
        source_name="sensors-raw",
    )

    metadata_raw = env.from_source(
        source=metadata_source(),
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
