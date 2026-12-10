"""Sensor JSON validation operator emitting keyed rows."""

from __future__ import annotations

import json
from collections.abc import Iterator

from pyflink.common import Row
from pyflink.datastream.functions import ProcessFunction
from pyflink.datastream.output_tag import OutputTag

from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import (
    REJECTED,
    reject,
)
from guardian_layer.utils.schema import Sensor


class ParseSensor(ProcessFunction):
    """Validate Sensor JSON once and emit a keyed row; invalid payloads go to DLQ."""

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | Row]:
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
        try:
            sensor = Sensor.model_validate(payload)
        except ValueError as e:  # pydantic's ValidationError included
            yield REJECTED, reject("E300_SCHEMA", str(e), payload)
            return
        yield Row(sensor.cluster_id, sensor.sensor_id, sensor.reading_id, value)
