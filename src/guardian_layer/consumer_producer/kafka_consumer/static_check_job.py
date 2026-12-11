"""Static-check job (#164).

telemetry-validated (plain Sensor JSON) -> StaticCheck per cluster on 20 s windows:
anomalies (keyed by device_id) to telemetry-anomaly, clean readings (keyed by
sensor_id) to model-verification, invalid records to telemetry-dlq.
"""

from __future__ import annotations

import os

from pyflink.common import Row, Types, WatermarkStrategy
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.table import StreamTableEnvironment

from guardian_layer.consumer_producer.kafka_consumer.jobs.sensor_validation import (
    DecryptJwe,
)
from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import (
    ANOMALY,
    PARSED_SENSOR_TYPE,
    ParseSensor,
    StaticCheckWindow,
    env_flag,
    validated_source,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.confirmation import (
    CONFIRMATION,
    CONFIRMATION_TOPIC,
    EncryptKeyedJwe,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import REJECTED
from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
    DLQ_TOPIC,
    KEYED_RECORD_TYPE,
    VALIDATED_TOPIC,
    add_keyed_kafka_sink,
)

ENVIRONMENT = os.getenv("ENVIRONMENT", "prod").strip().lower()
JWE_DECRYPT = env_flag("JWE_DECRYPT", default=True)
JWE_PEER = os.getenv("JWE_PEER", "guardian").strip().lower()
JWE_ENCRYPT_OUTPUT = env_flag("JWE_ENCRYPT_OUTPUT", default=True)
JWE_OUTPUT_PEER = os.getenv("JWE_OUTPUT_PEER", "guardian").strip().lower()
JWE_ENCRYPT_CONFIRMATION = env_flag(
    "JWE_ENCRYPT_CONFIRMATION",
    default=JWE_ENCRYPT_OUTPUT,
)
CONFIRMATION_JWE_PEER = os.getenv("CONFIRMATION_JWE_PEER", "twin").strip().lower()
ANOMALY_TOPIC = os.getenv("KAFKA_ANOMALY_TOPIC", "telemetry-anomaly")
VERIFICATION_TOPIC = os.getenv("KAFKA_VERIFICATION_TOPIC", "model-verification")
# its own group so offsets are tracked independently of raw-ingestor
GROUP_ID = os.getenv("STATIC_CHECK_GROUP_ID", "guardian-processor-static-check")
PARALLELISM = int(os.getenv("STATIC_CHECK_PARALLELISM", "6"))
WINDOW_SECONDS = int(os.getenv("STATIC_CHECK_WINDOW_SECONDS", "20"))
SLIDE_SECONDS = int(os.getenv("STATIC_CHECK_SLIDE_SECONDS", "5"))
EMIT_WINDOW_BATCH = env_flag("STATIC_CHECK_EMIT_BATCH", default=True)


def main() -> None:
    env = StreamExecutionEnvironment.get_execution_environment()
    env.set_parallelism(PARALLELISM)
    env.enable_checkpointing(30_000)

    table_env = StreamTableEnvironment.create(env)
    table_env.get_config().set("pipeline.name", "static-check-pipeline")

    raw = env.from_source(
        source=validated_source(group_id=GROUP_ID, topic=VALIDATED_TOPIC),
        watermark_strategy=WatermarkStrategy.no_watermarks(),
        source_name="telemetry-validated",
    )

    rejected_streams = []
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

    # invalid records leave here, so key_by below cannot fail on a bad one
    parsed = decrypted.process(ParseSensor(), output_type=PARSED_SENSOR_TYPE)
    rejected_streams.append(parsed.get_side_output(REJECTED))

    checked = parsed.key_by(
        lambda row: row[0],
        key_type=Types.STRING(),
    ).process(
        StaticCheckWindow(
            WINDOW_SECONDS,
            slide_seconds=SLIDE_SECONDS,
            emit_window_batches=EMIT_WINDOW_BATCH,
        ),
        output_type=KEYED_RECORD_TYPE,
    )

    rejected = (
        rejected_streams[0].union(*rejected_streams[1:])
        if len(rejected_streams) > 1
        else rejected_streams[0]
    )
    dlq = rejected.map(
        lambda body: Row(None, body),
        output_type=KEYED_RECORD_TYPE,
    )

    confirmations = checked.get_side_output(CONFIRMATION)
    if ENVIRONMENT == "prod" and JWE_ENCRYPT_CONFIRMATION:
        outbound_confirmations = confirmations.process(
            EncryptKeyedJwe(
                peer=CONFIRMATION_JWE_PEER,
                environment=ENVIRONMENT,
                encrypt_enabled=JWE_ENCRYPT_CONFIRMATION,
            ),
            output_type=KEYED_RECORD_TYPE,
        )
    else:
        outbound_confirmations = confirmations

    anomalies = checked.get_side_output(ANOMALY)
    if ENVIRONMENT == "prod" and JWE_ENCRYPT_OUTPUT:
        outbound_anomalies = anomalies.process(
            EncryptKeyedJwe(
                peer=JWE_OUTPUT_PEER,
                environment=ENVIRONMENT,
                encrypt_enabled=JWE_ENCRYPT_OUTPUT,
            ),
            output_type=KEYED_RECORD_TYPE,
        )
        outbound_dlq = dlq.process(
            EncryptKeyedJwe(
                peer=JWE_OUTPUT_PEER,
                environment=ENVIRONMENT,
                encrypt_enabled=JWE_ENCRYPT_OUTPUT,
            ),
            output_type=KEYED_RECORD_TYPE,
        )
    else:
        outbound_anomalies = anomalies
        outbound_dlq = dlq

    statement_set = table_env.create_statement_set()
    add_keyed_kafka_sink(table_env, statement_set, checked, VERIFICATION_TOPIC)
    add_keyed_kafka_sink(table_env, statement_set, outbound_anomalies, ANOMALY_TOPIC)
    add_keyed_kafka_sink(
        table_env, statement_set, outbound_confirmations, CONFIRMATION_TOPIC
    )
    add_keyed_kafka_sink(table_env, statement_set, outbound_dlq, DLQ_TOPIC)
    statement_set.execute()


if __name__ == "__main__":
    main()
