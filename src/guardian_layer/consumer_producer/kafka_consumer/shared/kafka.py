"""Shared Kafka connection, sink, and topic helpers for PyFlink jobs."""

import os
import re

from pyflink.common import Types
from pyflink.common.serialization import SimpleStringSchema
from pyflink.datastream import DataStream
from pyflink.datastream.connectors import DeliveryGuarantee
from pyflink.datastream.connectors.kafka import (
    KafkaRecordSerializationSchema,
    KafkaSink,
)
from pyflink.table import (
    DataTypes,
    Schema,
    StatementSet,
    StreamTableEnvironment,
    TableDescriptor,
)

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "broker:9092")
VALIDATED_TOPIC = os.getenv("KAFKA_VALIDATED_TOPIC", "telemetry-validated")
DLQ_TOPIC = os.getenv("KAFKA_DLQ_TOPIC", "telemetry-dlq")

KEYED_RECORD_TYPE = Types.ROW_NAMED(
    ["kafka_key", "payload"], [Types.STRING(), Types.STRING()]
)


def _is_prod() -> bool:
    return os.getenv("ENVIRONMENT", "prod").strip().lower() == "prod"


def _vault_secrets_dir() -> str:
    return os.getenv("VAULT_SECRETS_DIR", "/vault/secrets").strip() or "/vault/secrets"


def _read_password(username: str) -> str | None:
    password_file = os.getenv("KAFKA_PASSWORD_FILE", "").strip()
    if not password_file:
        if _is_prod():
            password_file = f"{_vault_secrets_dir()}/broker/kafka/{username}.password"
        else:
            env_password = os.getenv("KAFKA_PASSWORD")
            if env_password:
                return env_password
            fallback_file = "/run/secrets/kafka_client_password"
            if os.path.isfile(fallback_file):
                password_file = fallback_file
    if password_file:
        try:
            with open(password_file, encoding="utf-8") as f:
                return f.read().strip()
        except OSError as e:
            raise RuntimeError(
                f"Failed to read Kafka password from {password_file}: {e}"
            ) from e
    return os.getenv("KAFKA_PASSWORD")


def get_kafka_properties() -> dict[str, str]:
    """Build Kafka SASL/security client properties from environment variables.

    In ``ENVIRONMENT=prod``, CA and SASL password default to Vault Agent rendered
    paths under ``VAULT_SECRETS_DIR``; outside ``prod``, they fall back to
    ``.env`` / local Docker secret files.
    """
    properties: dict[str, str] = {}
    username = (os.getenv("KAFKA_USERNAME") or os.getenv("KAFKA_USER") or "").strip()
    if not username:
        return properties

    password = _read_password(username)
    if password:
        login_module = os.getenv(
            "KAFKA_LOGIN_MODULE",
            "org.apache.flink.kafka.shaded.org.apache.kafka.common.security.plain.PlainLoginModule",
        )
        security_protocol = os.getenv("KAFKA_SECURITY_PROTOCOL", "SASL_SSL")
        properties["security.protocol"] = security_protocol
        properties["sasl.mechanism"] = os.getenv("KAFKA_SASL_MECHANISM", "PLAIN")
        properties["sasl.jaas.config"] = (
            f'{login_module} required username="{username}" password="{password}";'
        )
        if "SSL" in security_protocol:
            ca_location = os.getenv("KAFKA_SSL_CA_LOCATION", "").strip()
            if not ca_location:
                ca_location = (
                    f"{_vault_secrets_dir()}/broker/kafka/ca.crt"
                    if _is_prod()
                    else "/etc/kafka/secrets/ca.crt"
                )
            if ca_location:
                properties["ssl.truststore.type"] = os.getenv(
                    "KAFKA_SSL_TRUSTSTORE_TYPE", "PEM"
                )
                properties["ssl.truststore.location"] = ca_location
    return properties


def kafka_sink(topic: str) -> KafkaSink:
    """Create an unkeyed at-least-once Kafka DataStream sink for string payloads."""
    builder = (
        KafkaSink.builder()
        .set_bootstrap_servers(BOOTSTRAP)
        .set_record_serializer(
            KafkaRecordSerializationSchema.builder()
            .set_topic(topic)
            .set_value_serialization_schema(SimpleStringSchema())
            .build()
        )
        .set_delivery_guarantee(DeliveryGuarantee.AT_LEAST_ONCE)
    )
    for key, value in get_kafka_properties().items():
        builder.set_property(key, value)
    builder.set_property("compression.type", os.getenv("KAFKA_COMPRESSION_TYPE", "lz4"))
    return builder.build()


def keyed_kafka_descriptor(topic: str) -> TableDescriptor:
    """Build a Kafka TableDescriptor writing `(kafka_key, payload)` with raw formats.

    Uses Flink SQL Kafka connector options so both Flink 1.20 and 2.x preserve
    explicit Kafka record keys with at-least-once delivery.
    """
    builder = (
        TableDescriptor.for_connector("kafka")
        .schema(
            Schema.new_builder()
            .column("kafka_key", DataTypes.STRING())
            .column("payload", DataTypes.STRING())
            .build()
        )
        .option("topic", topic)
        .option("properties.bootstrap.servers", BOOTSTRAP)
        .option("key.format", "raw")
        .option("key.fields", "kafka_key")
        .option("value.format", "raw")
        .option("value.fields-include", "EXCEPT_KEY")
        .option("sink.delivery-guarantee", "at-least-once")
    )
    for key, value in get_kafka_properties().items():
        builder.option(f"properties.{key}", value)
    builder.option(
        "properties.compression.type", os.getenv("KAFKA_COMPRESSION_TYPE", "lz4")
    )
    return builder.build()


def add_keyed_kafka_sink(
    table_env: StreamTableEnvironment,
    statement_set: StatementSet,
    stream: DataStream,
    topic: str,
) -> None:
    """Register a keyed Kafka sink table and add its insert to ``statement_set``."""
    safe_name = "sink_" + re.sub(r"[^a-zA-Z0-9_]", "_", topic)
    table_env.create_temporary_table(safe_name, keyed_kafka_descriptor(topic))
    statement_set.add_insert(safe_name, table_env.from_data_stream(stream))
