"""Kafka source and fallback sink builders for the raw-ingestor job."""

from __future__ import annotations

import os


def discarding_sink():
    from pyflink.datastream.connectors import Sink

    return Sink("org.apache.flink.streaming.api.functions.sink.v2.DiscardingSink")


def validated_source():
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

    builder = (
        KafkaSource.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_topics(os.getenv("RAW_INGESTOR_INPUT_TOPIC", VALIDATED_TOPIC))
        .set_group_id(os.getenv("KAFKA_GROUP_ID", "raw-ingestor"))
        .set_starting_offsets(
            KafkaOffsetsInitializer.committed_offsets(KafkaOffsetResetStrategy.EARLIEST)
        )
        .set_value_only_deserializer(SimpleStringSchema())
    )
    for key, value in get_kafka_properties().items():
        builder.set_property(key, value)
    return builder.build()
