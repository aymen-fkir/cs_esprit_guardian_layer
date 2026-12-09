"""Keyed 20 s processing-time window operator building FP32 feature batches."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import cast

from pyflink.common import Row, Types
from pyflink.datastream.functions import KeyedProcessFunction, RuntimeContext
from pyflink.datastream.state import ListStateDescriptor, ValueStateDescriptor

from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import TRUSTED
from guardian_layer.models.sensor import Sensor
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.logger import get_logger

from ..helpers.batch_codec import encode_batch_row
from ..helpers.features import build_short_window_batch
from ..helpers.metadata import load_model_meta

logger = get_logger(__name__)


class FeatureBatchWindow(KeyedProcessFunction):
    """Keyed by ``cluster_id``; builds one FP32 feature batch every ``window_seconds``.

    Window readings and the active processing-time timer are stored in Flink
    keyed state so they are checkpointed.
    """

    def __init__(
        self,
        window_seconds: int = 20,
        *,
        meta_path: str | None = None,
        min_rate: float | None = None,
    ) -> None:
        super().__init__()
        if window_seconds < 1:
            raise ValueError(f"window_seconds must be >= 1, got {window_seconds}")
        self._window_seconds = window_seconds
        self._window_ms = window_seconds * 1000
        self._meta_path = meta_path
        self._min_rate = min_rate

    def open(self, runtime_context: RuntimeContext) -> None:
        settings = get_settings()
        self._preprocessor = PreProcess()
        self._decompose = Decompose()
        self._meta = load_model_meta(self._meta_path)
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
        self._readings.add(raw)
        if self._timer.value() is None:
            self._set_timer(ctx)
        return iter(())

    def on_timer(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, timestamp: int, ctx: KeyedProcessFunction.OnTimerContext
    ) -> Iterator[Row]:
        window = list(self._readings.get())
        self._readings.clear()
        self._timer.clear()
        if not window:
            return

        readings = [Sensor.model_validate_json(raw, context=TRUSTED) for raw in window]
        batch = build_short_window_batch(
            self._preprocessor,
            self._decompose,
            self._meta,
            readings,
            window_seconds=float(self._window_seconds),
            min_rate=self._resolved_min_rate,
        )
        if batch.skipped_slow:
            logger.info(
                "Left slow sensors to the long-window model",
                skipped_slow=batch.skipped_slow,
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

    def _set_timer(self, ctx: KeyedProcessFunction.Context) -> None:
        now = ctx.timer_service().current_processing_time()
        boundary = (now // self._window_ms + 1) * self._window_ms  # pyright: ignore
        ctx.timer_service().register_processing_time_timer(boundary)
        self._timer.update(boundary)
