"""Keyed sliding/tumbling 20 s processing-time window running StaticCheck."""

from __future__ import annotations

import base64
import gzip
import json
import math
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import cast

from pyflink.common import Row, Types
from pyflink.datastream.functions import KeyedProcessFunction, RuntimeContext
from pyflink.datastream.output_tag import OutputTag
from pyflink.datastream.state import (
    ListStateDescriptor,
    MapStateDescriptor,
    ValueStateDescriptor,
)

from guardian_layer.consumer_producer.kafka_consumer.shared.confirmation import (
    CONFIRMATION,
    build_confirmation_verdict,
)
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.pipelines.static_check import StaticCheck
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import Anomalies, Sensor

from ..constants import ANOMALY, TRUSTED, WINDOW_BATCH_SCHEMA
from ..helpers.checks import anomaly_record, check_window

logger = get_logger(__name__)

# Compress large window_batch_v1 payloads so burst windows stay far below
# Kafka's 1 MiB default max.request.size / message.max.bytes limit.
_BATCH_COMPRESS_THRESHOLD_BYTES = 65_536


def _pack_entry(arrival_ms: int, raw: str) -> str:
    return f"{arrival_ms}\t{raw}"


def _unpack_entry(entry: str) -> tuple[int, str]:
    ts_str, raw = entry.split("\t", 1)
    return int(ts_str), raw


def _encode_window_batch(
    cluster_id: str,
    window_start: datetime,
    window_end: datetime,
    window_seconds: int,
    clean_raws: list[str],
    *,
    new_reading_ids: list[str] | None = None,
    compress_threshold: int = _BATCH_COMPRESS_THRESHOLD_BYTES,
) -> str:
    payload: dict[str, object] = {
        "schema": WINDOW_BATCH_SCHEMA,
        "cluster_id": cluster_id,
        "window_start": window_start.isoformat(),
        "window_end": window_end.isoformat(),
        "window_seconds": window_seconds,
    }
    if new_reading_ids is not None:
        payload["new_reading_ids"] = new_reading_ids
    raw_bytes = json.dumps(clean_raws, separators=(",", ":")).encode("utf-8")
    if len(raw_bytes) > compress_threshold:
        gz = gzip.compress(raw_bytes, compresslevel=1)
        payload["readings_gz_b64"] = base64.b64encode(gz).decode("ascii")
    else:
        payload["readings"] = clean_raws
    return json.dumps(payload, separators=(",", ":"))


class StaticCheckWindow(KeyedProcessFunction):
    """Keyed by cluster_id; a processing-time timer evaluates each window.

    Supports both tumbling windows (``slide_seconds == window_seconds``) and
    sliding windows (e.g. 20 s window sliding every 5 s). On each slide where
    new readings arrived, runs ``StaticCheck`` on the trailing ``window_seconds``
    of readings:
    - Anomalies go (keyed by ``device_id``) to the ``ANOMALY`` side output.
    - Clean readings go to the main output either as individual ``Sensor`` JSON
      rows (``emit_window_batches=False``, legacy default) or as one
      pre-windowed ``window_batch_v1`` envelope keyed by ``cluster_id``
      (``emit_window_batches=True``) so ``model-inference-pipeline`` scores the
      window immediately without a second 20 s wait.
    """

    def __init__(
        self,
        window_seconds: int = 20,
        *,
        slide_seconds: int | None = None,
        emit_window_batches: bool = False,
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
        self._emit_window_batches = emit_window_batches

    def open(self, runtime_context: RuntimeContext):
        self._checker = StaticCheck()
        self._preprocessor = PreProcess()
        down_after_ms = self._checker.settings.down_after_seconds * 1000
        # A sensor is down at its (max_silent + 1)th slide without a reading:
        # the slide ending its last reading's own interval counts too, so that
        # is never less than down_after_seconds after the reading.
        self._max_silent = math.ceil(down_after_ms / self._slide_ms)
        self._readings = runtime_context.get_list_state(
            ListStateDescriptor("window_readings", Types.STRING())
        )
        self._silent = runtime_context.get_map_state(  # sensor_id -> slides counted
            MapStateDescriptor("silent_windows", Types.STRING(), Types.INT())
        )
        self._timer = runtime_context.get_state(
            ValueStateDescriptor("window_timer", Types.LONG())
        )

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: Row, ctx: KeyedProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, Row]]:
        sensor_id = cast(str, value[1])
        reading_id = cast(str | None, value[2])
        raw = cast(str, value[3])
        if (
            self._silent.contains(sensor_id)
            and self._silent.get(sensor_id) > self._max_silent
        ):
            logger.info("Sensor recovered from outage", sensor_id=sensor_id)
            record = anomaly_record(sensor_id, None, reading_id)
            yield ANOMALY, Row(sensor_id, record.model_dump_json())
        self._silent.put(sensor_id, 0)
        if self._is_sliding:
            now: int = ctx.timer_service().current_processing_time()  # pyright: ignore
            self._readings.add(_pack_entry(now, raw))
        else:
            self._readings.add(raw)
        if self._timer.value() is None:
            self._set_timer(ctx)

    def on_timer(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, timestamp: int, ctx: KeyedProcessFunction.OnTimerContext
    ) -> Iterator[tuple[OutputTag, Row] | Row]:
        if self._is_sliding:
            entries = [_unpack_entry(e) for e in self._readings.get()]
            cutoff = timestamp - self._window_ms
            retained = [
                (arr_ms, raw) for arr_ms, raw in entries if cutoff < arr_ms <= timestamp
            ]
            self._readings.clear()
            for arr_ms, raw in retained:
                self._readings.add(_pack_entry(arr_ms, raw))

            slide_cutoff = timestamp - self._slide_ms
            new_indices = {
                idx for idx, (arr_ms, _) in enumerate(retained) if arr_ms > slide_cutoff
            }
            window = [raw for _, raw in retained] if new_indices else []
        else:
            window = list(self._readings.get())
            self._readings.clear()
            new_indices = set(range(len(window)))

        if window:
            yield from self._check(window, timestamp, new_indices)
        yield from self._count_silence()
        # keep advancing timers while a sensor of this cluster can still go down
        if any(count <= self._max_silent for count in self._silent.values()):
            self._set_timer(ctx)
        else:
            self._timer.clear()

    def _check(
        self, window: list[str], timestamp: int, new_indices: set[int]
    ) -> Iterator[tuple[OutputTag, Row] | Row]:
        readings = [
            Sensor.model_validate_json(value, context=TRUSTED) for value in window
        ]
        records = check_window(self._checker, self._preprocessor, readings)
        reasons_by_sensor: dict[str, list[str]] = {}
        for record in records:
            yield ANOMALY, Row(record.device_id, record.model_dump_json())
            if record.label is not None:
                reasons = reasons_by_sensor.setdefault(record.device_id, [])
                if record.label.value not in reasons:
                    reasons.append(record.label.value)
        flagged = {record.device_id for record in records}

        # Emit one UNTRUSTED verdict per newly arrived reading of a flagged sensor.
        # Clean readings are NOT published to telemetry-confirmation here; they pass
        # to model-verification so model-inference emits their final verdict.
        seen_flagged_rids: set[str] = set()
        for idx, reading in enumerate(readings):
            if idx not in new_indices or reading.sensor_id not in flagged:
                continue
            rid = reading.reading_id
            if not rid or rid in seen_flagged_rids:
                continue
            seen_flagged_rids.add(rid)
            verdict = build_confirmation_verdict(
                reading_id=rid,
                device_id=reading.sensor_id,
                trusted=False,
                reasons=reasons_by_sensor.get(reading.sensor_id, []),
            )
            yield CONFIRMATION, Row(reading.sensor_id, verdict)

        if self._emit_window_batches:
            clean_raws: list[str] = []
            new_reading_ids: list[str] = []
            seen_clean_rids: set[str] = set()
            for idx, (value, reading) in enumerate(zip(window, readings, strict=True)):
                if reading.sensor_id in flagged:
                    continue
                clean_raws.append(value)
                rid = reading.reading_id
                if idx in new_indices and rid and rid not in seen_clean_rids:
                    seen_clean_rids.add(rid)
                    new_reading_ids.append(rid)
            if clean_raws:
                cluster_id = readings[0].cluster_id
                window_end = datetime.fromtimestamp(timestamp / 1000.0, UTC)
                window_start = window_end - timedelta(seconds=self._window_seconds)
                envelope = _encode_window_batch(
                    cluster_id,
                    window_start,
                    window_end,
                    self._window_seconds,
                    clean_raws,
                    new_reading_ids=new_reading_ids,
                )
                yield Row(cluster_id, envelope)
            return

        for value, reading in zip(window, readings, strict=True):
            if reading.sensor_id not in flagged:
                yield Row(reading.sensor_id, value)

    def _count_silence(self) -> Iterator[tuple[OutputTag, Row]]:
        """Count this slide for every sensor not down yet, including those that sent
        in the interval it ends (see open)."""
        down_after = self._checker.settings.down_after_seconds
        for sensor_id, count in list(self._silent.items()):
            if count > self._max_silent:  # already reported
                continue
            self._silent.put(sensor_id, count + 1)
            if count + 1 > self._max_silent:
                silence = count * self._slide_ms / 1000
                self._checker.fired(
                    Anomalies.SENSOR_IS_DOWN, sensor_id, silence, down_after
                )
                record = anomaly_record(sensor_id, Anomalies.SENSOR_IS_DOWN)
                yield ANOMALY, Row(sensor_id, record.model_dump_json())

    def _set_timer(self, ctx: KeyedProcessFunction.Context) -> None:
        """A processing-time timer at the next slide boundary."""
        now = ctx.timer_service().current_processing_time()
        # PyFlink declares no return type, so the type checker sees None, not int
        boundary = (now // self._slide_ms + 1) * self._slide_ms  # pyright: ignore
        ctx.timer_service().register_processing_time_timer(boundary)
        self._timer.update(boundary)
