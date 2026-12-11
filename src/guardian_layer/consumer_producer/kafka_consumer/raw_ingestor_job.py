"""Raw-telemetry InfluxDB ingestor PyFlink job (``guardian-processor-raw-ingestor``)."""

from __future__ import annotations

import os

from pyflink.common import WatermarkStrategy
from pyflink.datastream import StreamExecutionEnvironment

from guardian_layer.consumer_producer.kafka_consumer.jobs.raw_ingestor import (
    build_pipeline,
    env_flag,
    validated_source,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
    DLQ_TOPIC,
    kafka_sink,
)


def main() -> None:
    parallelism = int(os.getenv("PARALLELISM", "6"))
    environment = os.getenv("ENVIRONMENT", "prod").strip().lower()
    jwe_decrypt = env_flag("JWE_DECRYPT", default=True)
    jwe_peer = os.getenv("JWE_PEER", "guardian").strip().lower()
    jwe_encrypt_dlq = env_flag("JWE_ENCRYPT_OUTPUT", default=True)
    jwe_output_peer = os.getenv("JWE_OUTPUT_PEER", "guardian").strip().lower()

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
        jwe_encrypt_dlq=jwe_encrypt_dlq,
        jwe_output_peer=jwe_output_peer,
    )
    flink.execute("guardian-processor-raw-ingestor")


if __name__ == "__main__":
    main()
