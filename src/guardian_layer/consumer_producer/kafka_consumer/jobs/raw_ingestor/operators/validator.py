"""Validation operator converting ``Sensor`` JSON directly to InfluxDB line protocol."""

from __future__ import annotations

import json
from collections.abc import Iterator

from pydantic import ValidationError
from pyflink.datastream.functions import ProcessFunction
from pyflink.datastream.output_tag import OutputTag

from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import (
    REJECTED,
    reject,
)
from guardian_layer.models.sensor import Sensor

from ..helpers.line_protocol import reading_to_point


class ValidateValidatedReading(ProcessFunction):
    """Validate ``Sensor`` JSON once and emit InfluxDB line protocol directly."""

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | str]:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as exc:
            yield REJECTED, reject("E100_DESERIALIZE", str(exc), value)
            return

        if not isinstance(payload, dict):
            yield (
                REJECTED,
                reject("E100_DESERIALIZE", "payload is not an object", value),
            )
            return

        try:
            sensor = Sensor.model_validate(payload)
        except ValidationError as exc:
            yield REJECTED, reject("E300_SCHEMA", exc.json(), payload)
            return
        except ValueError as exc:
            yield REJECTED, reject("E300_SCHEMA", str(exc), payload)
            return

        yield reading_to_point(sensor).to_line_protocol()
