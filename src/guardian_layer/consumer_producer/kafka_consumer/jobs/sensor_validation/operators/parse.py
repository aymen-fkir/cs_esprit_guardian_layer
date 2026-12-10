"""JSON deserialization and ``device_id`` presence validation operator."""

from __future__ import annotations

import json
from collections.abc import Iterator

from pyflink.datastream.functions import ProcessFunction
from pyflink.datastream.output_tag import OutputTag

from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import (
    REJECTED,
    reject,
)


class ParseJson(ProcessFunction):
    """First operator, always runs (dev and prod).

    Guarantees that everything downstream is a JSON object with a string
    ``device_id``, so ``key_by`` can never crash on a bad record.
    """

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | str]:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as e:
            yield REJECTED, reject("E100_DESERIALIZE", str(e), value)
            return

        if not isinstance(payload, dict):
            yield (
                REJECTED,
                reject("E100_DESERIALIZE", "payload is not an object", value),
            )
            return

        device_id = payload.get("device_id")
        if not isinstance(device_id, str) or not device_id:
            yield (
                REJECTED,
                reject(
                    "E101_MISSING_DEVICE_ID",
                    "device_id missing or not a string",
                    payload,
                ),
            )
            return

        yield value
