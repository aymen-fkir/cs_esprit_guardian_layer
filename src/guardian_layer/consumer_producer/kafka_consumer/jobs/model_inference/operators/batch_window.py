"""Windowing and direct-batch operators building FP32 feature batches."""

from __future__ import annotations

import base64
import gzip
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import cast

from pydantic import ValidationError
from pyflink.common import Row, Types
from pyflink.datastream.functions import (
    KeyedProcessFunction,
    ProcessFunction,
    RuntimeContext,
)
from pyflink.datastream.output_tag import OutputTag
from pyflink.datastream.state import ListStateDescriptor, ValueStateDescriptor

from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import (
    PARSED_SENSOR_TYPE,
    TRUSTED,
)
from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check.constants import (  # noqa: E501
    WINDOW_BATCH_SCHEMA,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.confirmation import (
    CONFIRMATION,
    build_confirmation_verdict,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import (
    REJECTED,
    reject,
)
from guardian_layer.models.sensor import Sensor
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.logger import get_logger

from ..helpers.batch_codec import encode_batch_row
from ..helpers.features import build_short_window_batch
from ..helpers.metadata import ServedMeta

logger = get_logger(__name__)

PREWINDOWED_BATCH = OutputTag("prewindowed_batch", Types.STRING())


def _slow_sensor_confirmations(
    readings: list[Sensor],
    scored_sensors: set[str],
    confirmation_reading_ids: set[str] | None,
) -> Iterator[tuple[OutputTag, Row]]:
    """Emit TRUSTED confirmations for clean slow readings skipped by short_window."""
    seen: set[str] = set()
    for reading in readings:
        if reading.sensor_id in scored_sensors:
            continue
        rid = reading.reading_id
        if not rid or rid in seen:
            continue
        if confirmation_reading_ids is not None and rid not in confirmation_reading_ids:
            continue
        seen.add(rid)
        verdict = build_confirmation_verdict(
            reading_id=rid,
            device_id=reading.sensor_id,
            trusted=True,
            reasons=(),
        )
        yield CONFIRMATION, Row(reading.sensor_id, verdict)


def _pack_entry(arrival_ms: int, raw: str) -> str:
    return f"{arrival_ms}\t{raw}"


def _unpack_entry(entry: str) -> tuple[int, str]:
    ts_str, raw = entry.split("\t", 1)
    return int(ts_str), raw


class ParseVerificationInput(ProcessFunction):
    """Split ``model-verification`` records into pre-windowed batches vs single sensors.

    - Pre-windowed ``window_batch_v1`` envelopes from ``static-check-pipeline`` are
      routed to ``PREWINDOWED_BATCH`` for immediate feature extraction (zero extra
      windowing delay).
    - Individual ``Sensor`` JSON messages remain supported and go to the main output
      for sliding ``FeatureBatchWindow`` buffering.
    - Malformed payloads go to ``REJECTED`` (DLQ).
    """

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str] | Row]:
        try:
            data = json.loads(value)
        except json.JSONDecodeError as exc:
            yield REJECTED, reject("E100_DESERIALIZE", str(exc), value)
            return
        if not isinstance(data, dict):
            yield REJECTED, reject("E100_DESERIALIZE", "expected JSON object", value)
            return

        if data.get("schema") == WINDOW_BATCH_SCHEMA:
            readings = data.get("readings")
            readings_gz = data.get("readings_gz_b64")
            has_plain = isinstance(readings, list) and bool(readings)
            has_gz = isinstance(readings_gz, str) and bool(readings_gz)
            if (
                not isinstance(data.get("cluster_id"), str)
                or not isinstance(data.get("window_start"), str)
                or not isinstance(data.get("window_end"), str)
                or not (has_plain or has_gz)
            ):
                yield (
                    REJECTED,
                    reject("E300_SCHEMA", "invalid window_batch_v1 envelope", value),
                )
                return
            yield PREWINDOWED_BATCH, value
            return

        try:
            sensor = Sensor.model_validate(data)
        except ValidationError as exc:
            yield REJECTED, reject("E300_SCHEMA", str(exc), value)
            return
        yield Row(sensor.cluster_id, sensor.sensor_id, sensor.reading_id, value)


class DirectFeatureBatch(ProcessFunction):
    """Stateless feature extractor for pre-windowed ``window_batch_v1`` envelopes.

    Eliminates the redundant second 20 s window wait when ``static-check-pipeline``
    already buffered and validated the trailing 20 s window.
    """

    def __init__(
        self,
        window_seconds: int = 20,
        *,
        model_name: str = "short_window",
        meta_path: str | None = None,
        min_rate: float | None = None,
    ) -> None:
        super().__init__()
        self._window_seconds = window_seconds
        self._model_name = model_name
        self._meta_path = meta_path
        self._min_rate = min_rate

    def open(self, runtime_context: RuntimeContext) -> None:
        settings = get_settings()
        self._preprocessor = PreProcess()
        self._decompose = Decompose()
        # in open(), not at submission: the served version lives on the volume
        self._meta = ServedMeta(self._meta_path, model_name=self._model_name)
        self._resolved_min_rate = (
            settings.inference.short_window_min_rate
            if self._min_rate is None
            else self._min_rate
        )

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: ProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, Row] | Row]:
        envelope = json.loads(value)
        cluster_id = str(envelope["cluster_id"])
        window_start = datetime.fromisoformat(envelope["window_start"]).astimezone(UTC)
        window_end = datetime.fromisoformat(envelope["window_end"]).astimezone(UTC)
        window_seconds = float(envelope.get("window_seconds", self._window_seconds))
        raw_new_ids = envelope.get("new_reading_ids")
        confirmation_ids: set[str] | None = (
            {str(rid) for rid in raw_new_ids if rid}
            if isinstance(raw_new_ids, list)
            else None
        )
        if "readings_gz_b64" in envelope:
            raw_readings = json.loads(
                gzip.decompress(base64.b64decode(envelope["readings_gz_b64"]))
            )
        else:
            raw_readings = envelope["readings"]

        readings = [
            Sensor.model_validate_json(raw, context=TRUSTED)
            if isinstance(raw, str)
            else Sensor.model_validate(raw, context=TRUSTED)
            for raw in raw_readings
        ]
        if not readings:
            return

        batch = build_short_window_batch(
            self._preprocessor,
            self._decompose,
            self._meta.current(),
            readings,
            window_seconds=window_seconds,
            min_rate=self._resolved_min_rate,
            confirmation_reading_ids=confirmation_ids,
        )
        if batch.skipped_slow:
            logger.info(
                "Left slow sensors to the long-window model",
                skipped_slow=batch.skipped_slow,
            )
        yield from _slow_sensor_confirmations(
            readings, set(batch.sensor_ids), confirmation_ids
        )
        if not batch.sensor_ids:
            return

        yield encode_batch_row(
            cluster_id,
            batch,
            window_start=window_start,
            window_end=window_end,
        )


class FeatureBatchWindow(KeyedProcessFunction):
    """Keyed by ``cluster_id``; builds one FP32 feature batch per window/slide.

    Supports tumbling (``slide_seconds == window_seconds``) and sliding windows
    (e.g. 20 s window sliding every 5 s) for single ``Sensor`` JSON messages
    published directly to ``model-verification``.
    """

    def __init__(
        self,
        window_seconds: int = 20,
        *,
        slide_seconds: int | None = None,
        model_name: str = "short_window",
        meta_path: str | None = None,
        min_rate: float | None = None,
    ) -> None:
        super().__init__()
        if window_seconds < 1:
            raise ValueError(f"window_seconds must be >= 1, got {window_seconds}")
        resolved_slide = window_seconds if slide_seconds is None else slide_seconds
        if resolved_slide < 1 or resolved_slide > window_seconds:
            raise ValueError(
                f"slide_seconds must satisfy 1 <= slide_seconds <= window_seconds "
                f"({window_seconds}), got {resolved_slide}"
            )
        self._window_seconds = window_seconds
        self._window_ms = window_seconds * 1000
        self._slide_seconds = resolved_slide
        self._slide_ms = resolved_slide * 1000
        self._is_sliding = resolved_slide < window_seconds
        self._model_name = model_name
        self._meta_path = meta_path
        self._min_rate = min_rate

    def open(self, runtime_context: RuntimeContext) -> None:
        settings = get_settings()
        self._preprocessor = PreProcess()
        self._decompose = Decompose()
        # in open(), not at submission: the served version lives on the volume
        self._meta = ServedMeta(self._meta_path, model_name=self._model_name)
        self._resolved_min_rate = (
            settings.inference.short_window_min_rate
            if self._min_rate is None
            else self._min_rate
        )
        self._readings = runtime_context.get_list_state(
            ListStateDescriptor("window_readings", Types.STRING())
        )
        self._timer = runtime_context.get_state(
            ValueStateDescriptor("window_timer", Types.LONG())
        )

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: Row, ctx: KeyedProcessFunction.Context
    ) -> Iterator[Row]:
        raw = cast(str, value[3])
        if self._is_sliding:
            now: int = ctx.timer_service().current_processing_time()  # pyright: ignore
            self._readings.add(_pack_entry(now, raw))
        else:
            self._readings.add(raw)
        if self._timer.value() is None:
            self._set_timer(ctx)
        return iter(())

    def on_timer(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, timestamp: int, ctx: KeyedProcessFunction.OnTimerContext
    ) -> Iterator[tuple[OutputTag, Row] | Row]:
        new_indices: set[int] | None = None
        if self._is_sliding:
            entries = [_unpack_entry(e) for e in self._readings.get()]
            cutoff = timestamp - self._window_ms
            # Retain entries with arr_ms > timestamp so readings queued ahead of this
            # timer (e.g. within a PyFlink bundle) are kept for the next slide.
            kept = [(arr_ms, raw) for arr_ms, raw in entries if arr_ms > cutoff]
            self._readings.clear()
            for arr_ms, raw in kept:
                self._readings.add(_pack_entry(arr_ms, raw))

            in_window = [(arr_ms, raw) for arr_ms, raw in kept if arr_ms <= timestamp]
            slide_cutoff = timestamp - self._slide_ms
            new_indices = {
                idx
                for idx, (arr_ms, _) in enumerate(in_window)
                if arr_ms > slide_cutoff
            }
            window = [raw for _, raw in in_window] if new_indices else []
            if kept:
                self._set_timer(ctx, after=timestamp)
            else:
                self._timer.clear()
        else:
            window = list(self._readings.get())
            self._readings.clear()
            self._timer.clear()

        if not window:
            return

        readings = [Sensor.model_validate_json(raw, context=TRUSTED) for raw in window]
        confirmation_ids: set[str] | None = (
            {rid for idx in new_indices if (rid := readings[idx].reading_id)}
            if new_indices is not None
            else None
        )
        batch = build_short_window_batch(
            self._preprocessor,
            self._decompose,
            self._meta.current(),
            readings,
            window_seconds=float(self._window_seconds),
            min_rate=self._resolved_min_rate,
            confirmation_reading_ids=confirmation_ids,
        )
        if batch.skipped_slow:
            logger.info(
                "Left slow sensors to the long-window model",
                skipped_slow=batch.skipped_slow,
            )
        yield from _slow_sensor_confirmations(
            readings, set(batch.sensor_ids), confirmation_ids
        )
        if not batch.sensor_ids:
            return

        window_end = datetime.fromtimestamp(timestamp / 1000.0, UTC)
        window_start = window_end - timedelta(seconds=self._window_seconds)
        yield encode_batch_row(
            readings[0].cluster_id,
            batch,
            window_start=window_start,
            window_end=window_end,
        )

    def _set_timer(
        self, ctx: KeyedProcessFunction.Context, *, after: int | None = None
    ) -> None:
        if after is not None:
            boundary = after + self._slide_ms
        else:
            now = ctx.timer_service().current_processing_time()
            boundary = (now // self._slide_ms + 1) * self._slide_ms  # pyright: ignore
        ctx.timer_service().register_processing_time_timer(boundary)
        self._timer.update(boundary)


__all__ = [
    "DirectFeatureBatch",
    "FeatureBatchWindow",
    "PARSED_SENSOR_TYPE",
    "PREWINDOWED_BATCH",
    "ParseVerificationInput",
]
