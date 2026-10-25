from __future__ import annotations

from collections.abc import Callable
from typing import Any


class KafkaConsumer:
    """Thin Kafka consumer that reads messages and hands them to the next stage."""

    def __init__(
        self,
        validator: Callable[[Any], Any] | object | None = None,
        *,
        consumer: Any | None = None,
        topic: str | None = None,
    ) -> None:
        self.validator = validator
        self.consumer = consumer
        self.topic = topic

    def connect(
        self,
        *,
        consumer: Any | None = None,
        topic: str | None = None,
        **_: Any,
    ) -> KafkaConsumer:
        if consumer is not None:
            self.consumer = consumer
        if topic is not None:
            self.topic = topic
        return self

    def consume(self, message: Any | None = None) -> Any:
        """Consume a single message and hand it off unchanged."""
        payload = message
        if payload is None and self.consumer is not None:
            payload = self._read_from_consumer()

        if payload is None:
            return None

        return self._hand_off(payload)

    def _read_from_consumer(self) -> Any:
        if self.consumer is None:
            return None

        for attr in ("poll", "consume", "recv", "receive", "get"):
            method = getattr(self.consumer, attr, None)
            if callable(method):
                return method()

        return self.consumer

    def _hand_off(self, message: Any) -> Any:
        if self.validator is None:
            return message

        for attr in (
            "validate",
            "handle",
            "process",
            "consume",
            "run",
            "forward",
            "next_step",
        ):
            method = getattr(self.validator, attr, None)
            if callable(method):
                return method(message)

        if callable(self.validator):
            return self.validator(message)

        return message

    def start(self) -> KafkaConsumer:
        return self

    def stop(self) -> None:
        return None

    def __call__(self, message: Any | None = None) -> Any:
        return self.consume(message)


kafka_consumer = KafkaConsumer
