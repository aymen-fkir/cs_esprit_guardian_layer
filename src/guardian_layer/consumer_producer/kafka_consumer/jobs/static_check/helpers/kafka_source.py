"""Kafka source builder for the static-check job."""

from __future__ import annotations

from pyflink.common.serialization import SimpleStringSchema
from pyflink.datastream.connectors.kafka import (
    KafkaOffsetResetStrategy,
    KafkaOffsetsInitializer,
    KafkaSource,
)

from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
    BOOTSTRAP,
    VALIDATED_TOPIC,
    get_kafka_properties,
)


def validated_source(*, group_id: str, topic: str = VALIDATED_TOPIC) -> KafkaSource:
    """Build the KafkaSource for validated telemetry consumed by static-check."""
    builder = (
        KafkaSource.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_topics(topic)
        .set_group_id(group_id)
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
