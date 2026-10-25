from __future__ import annotations

import json
import os
import time
from pathlib import Path
from uuid import uuid4

import pytest
from confluent_kafka import Consumer, Producer

from guardian_layer.consumer.kafka_consumer import KafkaConsumer


def test_produced_message_is_consumed_from_kafka() -> None:
    if os.getenv("RUN_KAFKA_INTEGRATION") != "1":
        pytest.skip("Set RUN_KAFKA_INTEGRATION=1 to run the Kafka integration test.")

    root = Path(__file__).resolve().parents[2]
    password = os.getenv("KAFKA_TEST_PASSWORD")
    if password is None:
        password_file = root / "secrets" / "kafka_admin_password.txt"
        if not password_file.is_file():
            pytest.fail(
                "Set KAFKA_TEST_PASSWORD or create "
                "secrets/kafka_admin_password.txt before running the Kafka test."
            )
        password = password_file.read_text(encoding="utf-8").strip()

    bootstrap_servers = os.getenv(
        "KAFKA_TEST_BOOTSTRAP_SERVERS",
        "localhost:29094,localhost:29095,localhost:29096",
    )
    topic = os.getenv("KAFKA_TEST_TOPIC", "spatial-anomalies")
    username = os.getenv("KAFKA_TEST_USERNAME", "admin")
    client_config = {
        "bootstrap.servers": bootstrap_servers,
        "security.protocol": "SASL_PLAINTEXT",
        "sasl.mechanism": "PLAIN",
        "sasl.username": username,
        "sasl.password": password,
    }

    message_id = uuid4().hex
    expected = {"id": message_id, "source": "kafka-integration-test"}
    producer = Producer({**client_config, "acks": "all"})
    raw_consumer = Consumer(
        {
            **client_config,
            "group.id": f"kafka-integration-test-{message_id}",
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )

    try:
        raw_consumer.subscribe([topic])
        delivery_errors: list[str] = []
        producer.produce(
            topic,
            key=message_id.encode("utf-8"),
            value=json.dumps(expected).encode("utf-8"),
            on_delivery=lambda error, _: (
                delivery_errors.append(str(error)) if error else None
            ),
        )
        assert producer.flush(timeout=10) == 0, "Kafka producer did not flush in time."
        assert not delivery_errors, f"Kafka producer delivery failed: {delivery_errors}"

        consumer = KafkaConsumer(consumer=raw_consumer)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            message = consumer.consume()
            if message is None:
                time.sleep(0.05)
                continue
            error = message.error()
            assert error is None, f"Kafka returned an error: {error}"
            if message.key() == message_id.encode("utf-8"):
                assert json.loads(message.value()) == expected
                return

        pytest.fail(f"Kafka did not deliver message {message_id} within 15 seconds.")
    finally:
        raw_consumer.close()
