"""Static-check job (#164).

telemetry-validated (plain Sensor JSON) -> StaticCheck per cluster on 20 s windows:
anomalies (keyed by device_id) to telemetry-anomaly, clean readings (keyed by
sensor_id) to model-verification, invalid records to telemetry-dlq.
"""

import os

from pyflink.common import Row, Types, WatermarkStrategy
from pyflink.common.serialization import SimpleStringSchema
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.connectors.kafka import (
    KafkaOffsetResetStrategy,
    KafkaOffsetsInitializer,
    KafkaSource,
)
from pyflink.table import StreamTableEnvironment

from guardian_layer.consumer_producer.kafka_consumer.jobs.functions import (
    DecryptJwe,
)
from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import (
    ANOMALY,
    PARSED_SENSOR_TYPE,
    ParseSensor,
    StaticCheckWindow,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import REJECTED
from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
    BOOTSTRAP,
    DLQ_TOPIC,
    KEYED_RECORD_TYPE,
    VALIDATED_TOPIC,
    add_keyed_kafka_sink,
    get_kafka_properties,
)


def _env_flag(name: str, *, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes")


ENVIRONMENT = os.getenv("ENVIRONMENT", "prod").strip().lower()
JWE_DECRYPT = _env_flag("JWE_DECRYPT", default=True)
JWE_PEER = os.getenv("JWE_PEER", "guardian").strip().lower()
ANOMALY_TOPIC = os.getenv("KAFKA_ANOMALY_TOPIC", "telemetry-anomaly")
VERIFICATION_TOPIC = os.getenv("KAFKA_VERIFICATION_TOPIC", "model-verification")
# its own group so offsets are tracked independently of raw-ingestor
GROUP_ID = os.getenv("STATIC_CHECK_GROUP_ID", "guardian-processor-static-check")
PARALLELISM = int(os.getenv("STATIC_CHECK_PARALLELISM", "3"))
WINDOW_SECONDS = int(os.getenv("STATIC_CHECK_WINDOW_SECONDS", "20"))


def validated_source() -> KafkaSource:
    builder = (
        KafkaSource.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_topics(VALIDATED_TOPIC)
        .set_group_id(GROUP_ID)
        # LATEST on the first start only: windows are in processing time, so a week
        # of retained history would be checked as if it had all just arrived
        .set_starting_offsets(
            KafkaOffsetsInitializer.committed_offsets(KafkaOffsetResetStrategy.LATEST)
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

    table_env = StreamTableEnvironment.create(env)
    table_env.get_config().set("pipeline.name", "static-check-pipeline")

    raw = env.from_source(
        source=validated_source(),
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
    ).process(StaticCheckWindow(WINDOW_SECONDS), output_type=KEYED_RECORD_TYPE)

    rejected = (
        rejected_streams[0].union(*rejected_streams[1:])
        if len(rejected_streams) > 1
        else rejected_streams[0]
    )
    dlq = rejected.map(
        lambda body: Row(None, body),
        output_type=KEYED_RECORD_TYPE,
    )

    statement_set = table_env.create_statement_set()
    add_keyed_kafka_sink(table_env, statement_set, checked, VERIFICATION_TOPIC)
    add_keyed_kafka_sink(
        table_env, statement_set, checked.get_side_output(ANOMALY), ANOMALY_TOPIC
    )
    add_keyed_kafka_sink(table_env, statement_set, dlq, DLQ_TOPIC)
    statement_set.execute()


if __name__ == "__main__":
    main()
