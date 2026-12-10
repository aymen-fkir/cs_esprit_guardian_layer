"""Outcome router splitting anomalies (main), confirmations (side), and DLQ (side)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, cast

from pyflink.common import Row
from pyflink.datastream.functions import ProcessFunction

from guardian_layer.consumer_producer.kafka_consumer.shared.confirmation import (
    CONFIRMATION,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import REJECTED

from ..constants import OUTCOME_CONFIRMATION, OUTCOME_DLQ


class RouteInferenceOutcome(ProcessFunction):
    """Split ``INFERENCE_OUTCOME_TYPE`` into anomalies, confirmations, and DLQ."""

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: Row, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[Any, Any] | Row]:
        route = cast(str, value[0])
        kafka_key = cast(str, value[1])
        payload = cast(str, value[2])
        if route == OUTCOME_DLQ:
            yield REJECTED, payload
        elif route == OUTCOME_CONFIRMATION:
            yield CONFIRMATION, Row(kafka_key, payload)
        else:
            yield Row(kafka_key, payload)
