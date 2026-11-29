"""Static-check job (#164).

telemetry-validated (plain Sensor JSON) -> StaticCheck per cluster on 20 s windows:
anomalies to telemetry-anomaly, clean readings to model-verification, invalid
records to telemetry-dlq.
"""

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

from guardian_layer.consumer_producer.kafka_consumer.job import (
    BOOTSTRAP,
    DLQ_TOPIC,
    VALIDATED_TOPIC,
    get_kafka_properties,
    kafka_sink,
)
from guardian_layer.consumer_producer.kafka_consumer.jobs.functions import REJECTED
from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import (
    ANOMALY,
    ParseSensor,
    StaticCheckWindow,
)

ANOMALY_TOPIC = os.getenv("KAFKA_ANOMALY_TOPIC", "telemetry-anomaly")
VERIFICATION_TOPIC = os.getenv("KAFKA_VERIFICATION_TOPIC", "model-verification")
# its own group: sharing the Orchestrator's would split the partitions between them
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

    # invalid records leave here, so key_by below cannot fail on a bad one
    parsed = env.from_source(
        source=validated_source(),
        watermark_strategy=WatermarkStrategy.no_watermarks(),
        source_name="telemetry-validated",
    ).process(ParseSensor(), output_type=Types.STRING())

    checked = parsed.key_by(
        lambda value: json.loads(value)["cluster_id"],
        key_type=Types.STRING(),
    ).process(StaticCheckWindow(WINDOW_SECONDS), output_type=Types.STRING())

    checked.sink_to(kafka_sink(VERIFICATION_TOPIC))
    checked.get_side_output(ANOMALY).sink_to(kafka_sink(ANOMALY_TOPIC))
    parsed.get_side_output(REJECTED).sink_to(kafka_sink(DLQ_TOPIC))

    env.execute("static-check-pipeline")


if __name__ == "__main__":
    main()
