from guardian_layer.consumer.kafka_consumer import KafkaConsumer


def test_consume_reads_from_injected_consumer_and_hands_message_to_validator() -> None:
    message = {"reading": 42}
    handed_off: list[dict[str, int]] = []

    def validate(payload: dict[str, int]) -> dict[str, int]:
        handed_off.append(payload)
        return payload

    class StubConsumer:
        def poll(self) -> dict[str, int]:
            return message

    consumer = KafkaConsumer(validator=validate, consumer=StubConsumer())

    result = consumer.consume()

    assert result is message
    assert handed_off == [message]
