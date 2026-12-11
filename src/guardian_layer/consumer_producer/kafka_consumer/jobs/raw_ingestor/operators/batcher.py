"""Keyed micro-batcher buffering InfluxDB line-protocol strings in Flink state."""

from __future__ import annotations

import os
from collections.abc import Iterator

from pyflink.common import Row, Types
from pyflink.datastream.functions import KeyedProcessFunction, RuntimeContext
from pyflink.datastream.state import ListStateDescriptor, ValueStateDescriptor


class InfluxBatcher(KeyedProcessFunction):
    """Keyed micro-batcher buffering line-protocol strings in checkpointed state.

    Flushes whenever a shard reaches ``batch_size`` lines OR ``flush_interval_ms``
    elapses in processing time—whichever happens first. Appends are O(1) via
    ``ListState`` + an explicit ``ValueState`` counter.
    """

    def __init__(
        self,
        *,
        batch_size: int | None = None,
        flush_interval_ms: int | None = None,
    ) -> None:
        super().__init__()
        if batch_size is not None and batch_size < 1:
            raise ValueError("INFLUXDB_BATCH_SIZE must be at least 1")
        if flush_interval_ms is not None and flush_interval_ms < 1:
            raise ValueError("INFLUXDB_FLUSH_INTERVAL_MS must be at least 1")
        self._batch_size = batch_size
        self._flush_interval_ms = flush_interval_ms

    def open(self, runtime_context: RuntimeContext) -> None:
        self._resolved_batch_size = (
            self._batch_size
            if self._batch_size is not None
            else int(os.getenv("INFLUXDB_BATCH_SIZE", "1000"))
        )
        self._resolved_flush_interval_ms = (
            self._flush_interval_ms
            if self._flush_interval_ms is not None
            else int(os.getenv("INFLUXDB_FLUSH_INTERVAL_MS", "1000"))
        )
        if self._resolved_batch_size < 1:
            raise ValueError("INFLUXDB_BATCH_SIZE must be at least 1")
        if self._resolved_flush_interval_ms < 1:
            raise ValueError("INFLUXDB_FLUSH_INTERVAL_MS must be at least 1")

        self._lines = runtime_context.get_list_state(
            ListStateDescriptor("influx_batch_lines", Types.STRING())
        )
        self._count = runtime_context.get_state(
            ValueStateDescriptor("influx_batch_count", Types.INT())
        )
        self._timer = runtime_context.get_state(
            ValueStateDescriptor("influx_batch_timer", Types.LONG())
        )

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: KeyedProcessFunction.Context
    ) -> Iterator[Row]:
        self._lines.add(value)
        count = int(self._count.value() or 0) + 1
        if count >= self._resolved_batch_size:
            yield from self._flush(ctx)
            return

        self._count.update(count)
        if self._timer.value() is None:
            now = ctx.timer_service().current_processing_time()
            deadline = now + self._resolved_flush_interval_ms  # pyright: ignore
            ctx.timer_service().register_processing_time_timer(deadline)
            self._timer.update(deadline)

    def on_timer(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, timestamp: int, ctx: KeyedProcessFunction.OnTimerContext
    ) -> Iterator[Row]:
        self._timer.clear()
        yield from self._flush(ctx)

    def _flush(
        self,
        ctx: KeyedProcessFunction.Context | KeyedProcessFunction.OnTimerContext,
    ) -> Iterator[Row]:
        lines = list(self._lines.get())
        self._lines.clear()
        self._count.clear()
        active_timer = self._timer.value()
        if active_timer is not None:
            ctx.timer_service().delete_processing_time_timer(active_timer)
            self._timer.clear()
        if not lines:
            return
        shard = str(ctx.get_current_key())
        yield Row(shard, len(lines), "\n".join(lines))
