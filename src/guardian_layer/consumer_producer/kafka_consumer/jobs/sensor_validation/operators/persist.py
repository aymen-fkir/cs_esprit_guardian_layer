"""Batched operator sinking transformed ``Sensor`` rows to ``processed_readings``."""

from __future__ import annotations

import json
import zlib
from collections.abc import Iterator
from datetime import UTC

from pyflink.common import Types
from pyflink.datastream.functions import KeyedProcessFunction, RuntimeContext
from pyflink.datastream.state import ListStateDescriptor, ValueStateDescriptor

from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import reject
from guardian_layer.consumer_producer.kafka_consumer.shared.supabase_sink import (
    ProcessedReadingRecord,
    SupabaseProcessedSink,
    SupabaseSinkError,
)
from guardian_layer.models.sensor import Sensor
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)

_TRUSTED = {"trusted": True}


def shard_for_sensor_json(value: str, num_shards: int) -> str:
    """Deterministic shard key derived from ``sensor_id`` without full JSON parsing."""
    marker = '"sensor_id"'
    start = value.find(marker)
    key = value
    if start != -1:
        colon = value.find(":", start + len(marker))
        if colon != -1:
            q1 = value.find('"', colon + 1)
            if q1 != -1:
                q2 = value.find('"', q1 + 1)
                if q2 != -1:
                    key = value[q1 + 1 : q2]
    return str(zlib.crc32(key.encode("utf-8")) % max(1, num_shards))


def sensor_to_processed_record(sensor: Sensor) -> ProcessedReadingRecord:
    """Convert an internally-transformed ``Sensor`` to a ``ProcessedReadingRecord``.

    Preserves ``sensor.reading_id`` verbatim without modifying or regenerating it.
    """
    ts = (
        sensor.timestamp.astimezone(UTC)
        if sensor.timestamp.tzinfo is not None
        else sensor.timestamp.replace(tzinfo=UTC)
    )
    metadata = (
        sensor.metadata.model_dump(mode="json") if sensor.metadata is not None else None
    )
    flags = (
        [flag.value for flag in sensor.quality_flags] if sensor.quality_flags else None
    )
    return ProcessedReadingRecord(
        reading_id=sensor.reading_id,
        sensor_id=sensor.sensor_id,
        cluster_id=sensor.cluster_id,
        timestamp=ts,
        value=sensor.value,
        unit=sensor.unit,
        sensor_metadata=metadata,
        quality_flags=flags,
    )


class PersistProcessedReadings(KeyedProcessFunction):
    """Buffer transformed ``Sensor`` JSON and batch-sink to Postgres/Supabase.

    Emits DLQ JSON strings (main output) only when database persistence fails after
    retries, so ``sensor-validation-pipeline`` can union errors into ``telemetry-dlq``
    without blocking ``telemetry-validated``.
    """

    def __init__(
        self,
        *,
        database_url: str | None = None,
        batch_size: int = 200,
        flush_interval_ms: int = 1000,
        retries: int = 3,
        backoff_s: float = 0.5,
        sink: SupabaseProcessedSink | None = None,
    ) -> None:
        super().__init__()
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if flush_interval_ms < 1:
            raise ValueError(f"flush_interval_ms must be >= 1, got {flush_interval_ms}")
        self._database_url = database_url
        self._batch_size = batch_size
        self._flush_interval_ms = flush_interval_ms
        self._retries = retries
        self._backoff_s = backoff_s
        self._sink = sink

    def open(self, runtime_context: RuntimeContext) -> None:
        if self._sink is None:
            self._sink = SupabaseProcessedSink(
                database_url=self._database_url,
                retries=self._retries,
                backoff_s=self._backoff_s,
            )
            if not self._sink.enabled:
                logger.warning(
                    "Processed-readings DB sink disabled: no database URL configured"
                )
        self._buffer = runtime_context.get_list_state(
            ListStateDescriptor("processed_buffer", Types.STRING())
        )
        self._count = runtime_context.get_state(
            ValueStateDescriptor("processed_count", Types.INT())
        )
        self._timer = runtime_context.get_state(
            ValueStateDescriptor("processed_flush_timer", Types.LONG())
        )

    def close(self) -> None:
        if self._sink is not None:
            self._sink.close()

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: KeyedProcessFunction.Context
    ) -> Iterator[str]:
        if self._sink is None or not self._sink.enabled:
            return

        self._buffer.add(value)
        count = (self._count.value() or 0) + 1
        self._count.update(count)

        if count >= self._batch_size:
            active_timer = self._timer.value()
            if active_timer is not None:
                timer_svc = ctx.timer_service()
                if hasattr(timer_svc, "delete_processing_time_timer"):
                    timer_svc.delete_processing_time_timer(active_timer)
                self._timer.clear()
            yield from self._flush()
        elif self._timer.value() is None:
            now: int = ctx.timer_service().current_processing_time()  # pyright: ignore
            fire_at = now + self._flush_interval_ms
            ctx.timer_service().register_processing_time_timer(fire_at)
            self._timer.update(fire_at)

    def on_timer(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, timestamp: int, ctx: KeyedProcessFunction.OnTimerContext
    ) -> Iterator[str]:
        self._timer.clear()
        if self._sink is None or not self._sink.enabled:
            return
        yield from self._flush()

    def _flush(self) -> Iterator[str]:
        raw_items = list(self._buffer.get())
        self._buffer.clear()
        self._count.clear()
        if not raw_items or self._sink is None or not self._sink.enabled:
            return

        records: list[ProcessedReadingRecord] = []
        for raw in raw_items:
            sensor = Sensor.model_validate_json(raw, context=_TRUSTED)
            records.append(sensor_to_processed_record(sensor))

        try:
            self._sink.persist_processed_readings(records)
        except SupabaseSinkError as exc:
            logger.error(
                "Processed-readings DB sink failed; routing summary to DLQ",
                signal=exc.signal,
                error_code=exc.error_code,
                reason=exc.reason,
                rows=len(records),
            )
            yield reject(
                exc.error_code,
                exc.reason,
                json.dumps(
                    {
                        "signal": exc.signal,
                        "table": "processed_readings",
                        "count": len(records),
                        "reading_ids": [r.reading_id for r in records[:20]],
                    }
                ),
            )
