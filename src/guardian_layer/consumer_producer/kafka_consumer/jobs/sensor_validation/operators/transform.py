"""Data transformation and ``Sensor`` schema validation operators."""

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
from guardian_layer.data_transformer.factory_transformer import TransformerFactory
from guardian_layer.data_transformer.transformer.twin_v1 import (
    TransformDropped,
    TransformRejected,
)


class EnrichAndTransform(ProcessFunction):
    """Build and validate the Sensor model. Emits sensor JSON."""

    def __init__(self, transformer_name: str = "twin_v1"):
        super().__init__()
        self._name = transformer_name

    def open(self, runtime_context):
        self._transformer = TransformerFactory.create(self._name)

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | str]:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as e:
            yield REJECTED, reject("E100_DESERIALIZE", str(e), value)
            return

        try:
            sensor = self._transformer.transform(payload)
        except TransformDropped:
            return
        except TransformRejected as e:
            yield REJECTED, reject(e.code, e.detail, payload)
            return
        except ValidationError as e:
            yield REJECTED, reject("E300_SCHEMA", e.json(), payload)
            return
        except ValueError as e:
            yield REJECTED, reject("E400_SENSOR_VALIDATION", str(e), payload)
            return
        except Exception as e:
            yield REJECTED, reject("E500_ENRICHMENT", repr(e), payload)
            return

        yield sensor.model_dump_json()


class TransformTwin(ProcessFunction):
    """Transform inbound Twin payloads into validated ``Sensor`` JSON."""

    def __init__(self, transformer_name: str = "twin_v1"):
        super().__init__()
        self._name = transformer_name

    def open(self, runtime_context):
        self._transformer = TransformerFactory.create(self._name)

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | str]:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as e:
            yield REJECTED, reject("E100_DESERIALIZE", str(e), value)
            return

        try:
            sensor = self._transformer.transform(payload)
        except TransformDropped:
            return  # expected; skip, optionally count a metric
        except TransformRejected as e:
            yield REJECTED, reject(e.code, e.detail, payload)
            return
        except Exception as e:
            yield REJECTED, reject("E400_SENSOR_VALIDATION", repr(e), payload)
            return

        yield sensor.model_dump_json()
