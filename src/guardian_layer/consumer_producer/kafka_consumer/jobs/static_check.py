"""Operators of the static-check job (#164).

StaticCheck on 20 s processing-time windows, keyed by cluster_id so spoofed_data
sees every neighbour. Window readings and liveness counters are Flink keyed state,
so they are checkpointed. As in functions.py, operators pass JSON strings.
"""

import json
import math
from collections.abc import Iterator
from datetime import UTC, datetime

from pyflink.common import Types
from pyflink.datastream.functions import (
    KeyedProcessFunction,
    ProcessFunction,
    RuntimeContext,
)
from pyflink.datastream.output_tag import OutputTag
from pyflink.datastream.state import (
    ListStateDescriptor,
    MapStateDescriptor,
    ValueStateDescriptor,
)

from guardian_layer.consumer_producer.kafka_consumer.jobs.functions import (
    REJECTED,
    reject,
)
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.pipelines.static_check import StaticCheck
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import (
    SENSOR_RULES,
    Anomalies,
    AnomalyRecord,
    Sensor,
    SensorSummary,
    SensorType,
)

logger = get_logger(__name__)

ANOMALY = OutputTag("anomaly", Types.STRING())

TRUSTED = {"trusted": True}


def anomaly_record(
    sensor_id: str, label: Anomalies | None, reading_id: str | None = None
) -> AnomalyRecord:
    """A record detected now; label None means the sensor is back to normal."""
    return AnomalyRecord(
        device_id=sensor_id,
        reading_id=reading_id,
        label=label,
        detected_at=datetime.now(UTC),
    )


def value_range_of(
    preprocessor: PreProcess, own: list[Sensor], cluster: list[Sensor]
) -> tuple[float, float] | None:
    """The sensor's range, picked as Orchestrator.process_pipeline does: its own or
    its cluster's (PreProcess.find_range), else the rule of its type."""
    value_range = preprocessor.find_range(own, cluster)
    if value_range is None and own[0].metadata is not None:
        try:
            rule = SENSOR_RULES.get(SensorType(own[0].metadata.type))
        except ValueError:  # a type with no rule
            return None
        if rule is not None:
            return rule.lower, rule.upper
    return value_range


def spatial_deltas(
    preprocessor: PreProcess, readings: list[Sensor]
) -> dict[str, dict[str, float]]:
    """How far each sensor of one cluster window is from its nearest neighbours:
    has_range, spatial_delta_mean, spatial_delta_last and neighbor_count, the values
    StaticCheck.spoofed_data reads.

    Computed as ai.datasets.windows.process_window does, without its model features
    (they would pull the datasets package into the Flink image), and with the range
    of value_range_of, so a type rule counts as a range here as in out_of_range.
    """
    unique, _ = preprocessor.deduplicate(preprocessor.finite(readings))
    by_sensor: dict[str, list[Sensor]] = {}
    for reading in unique:
        by_sensor.setdefault(reading.sensor_id, []).append(reading)

    summaries: list[SensorSummary] = []
    has_range: dict[str, float] = {}
    for sensor_id, own in by_sensor.items():
        value_range = value_range_of(preprocessor, own, unique)
        _, raw = preprocessor.sensor_series(own)
        values = preprocessor.normalize(raw, value_range)
        lat, lon = preprocessor.location(own)
        cluster = preprocessor.cluster_key(own[0])
        summaries.append(
            SensorSummary(
                sensor_id, cluster, lat, lon, float(values.mean()), float(values[-1])
            )
        )
        has_range[sensor_id] = float(value_range is not None)

    return {
        sensor_id: {"has_range": has_range[sensor_id], **deltas}
        for sensor_id, deltas in preprocessor.spatial_features(summaries).items()
    }


def check_window(
    checker: StaticCheck, preprocessor: PreProcess, readings: list[Sensor]
) -> list[AnomalyRecord]:
    """out_of_range and spoofed_data on one cluster window: one record per hit."""
    by_sensor: dict[str, list[Sensor]] = {}
    for reading in readings:
        by_sensor.setdefault(reading.sensor_id, []).append(reading)

    records: list[AnomalyRecord] = []
    for sensor_id, own in by_sensor.items():
        value_range = value_range_of(preprocessor, own, readings)
        result = checker.out_of_range(own, value_range)
        if value_range is not None and result is Anomalies.OUT_OF_RANGE:
            low, high = value_range
            # out_of_range judges finite values only, so a NaN is never the culprit
            first = next(
                r
                for r in own
                if math.isfinite(r.value) and (r.value < low or r.value > high)
            )
            records.append(
                anomaly_record(sensor_id, Anomalies.OUT_OF_RANGE, first.reading_id)
            )

    for sensor_id, features in spatial_deltas(preprocessor, readings).items():
        if checker.spoofed_data(sensor_id, features) is Anomalies.SPOOFED_DATA:
            records.append(anomaly_record(sensor_id, Anomalies.SPOOFED_DATA))
    return records


class ParseSensor(ProcessFunction):
    """Pass valid Sensor JSON through unchanged; the rest goes to the DLQ."""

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
        try:
            Sensor.model_validate(payload)
        except ValueError as e:  # pydantic's ValidationError included
            yield REJECTED, reject("E300_SCHEMA", str(e), payload)
            return
        yield value


class StaticCheckWindow(KeyedProcessFunction):
    """Keyed by cluster_id; a processing-time timer closes each window.

    At each close: StaticCheck on the buffered readings (anomalies to the ANOMALY
    side output, readings of the other sensors to the main output), then the
    liveness count: a sensor silent past down_after_seconds is reported once as
    sensor_is_down, and with label None when it comes back. Silence is counted in
    windows, not compared with stored clock times, so a restart from a checkpoint
    does not report every sensor as down.
    """

    def __init__(self, window_seconds: int = 20):
        super().__init__()
        self._window_ms = window_seconds * 1000

    def open(self, runtime_context: RuntimeContext):
        self._checker = StaticCheck()
        self._preprocessor = PreProcess()
        down_after_ms = self._checker.settings.down_after_seconds * 1000
        # a sensor is down at its (max_silent + 1)th close without a reading: the
        # close that ends its last reading's own window counts too, so that is never
        # less than down_after_seconds after the reading
        self._max_silent = math.ceil(down_after_ms / self._window_ms)
        self._readings = runtime_context.get_list_state(
            ListStateDescriptor("window_readings", Types.STRING())
        )
        self._silent = runtime_context.get_map_state(  # sensor_id -> closes counted
            MapStateDescriptor("silent_windows", Types.STRING(), Types.INT())
        )
        self._timer = runtime_context.get_state(
            ValueStateDescriptor("window_timer", Types.LONG())
        )

    def process_element(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, value: str, ctx: KeyedProcessFunction.Context
    ) -> Iterator[tuple[OutputTag, str]]:
        sensor = Sensor.model_validate_json(value, context=TRUSTED)
        sensor_id = sensor.sensor_id
        if (
            self._silent.contains(sensor_id)
            and self._silent.get(sensor_id) > self._max_silent
        ):
            logger.info("Sensor recovered from outage", sensor_id=sensor_id)
            record = anomaly_record(sensor_id, None, sensor.reading_id)
            yield ANOMALY, record.model_dump_json()
        self._silent.put(sensor_id, 0)
        self._readings.add(value)
        if self._timer.value() is None:
            self._set_timer(ctx)

    def on_timer(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, timestamp: int, ctx: KeyedProcessFunction.OnTimerContext
    ) -> Iterator[tuple[OutputTag, str] | str]:
        window = list(self._readings.get())
        self._readings.clear()
        if window:
            yield from self._check(window)
        yield from self._count_silence()
        # keep closing windows while a sensor of this cluster can still go down
        if any(count <= self._max_silent for count in self._silent.values()):
            self._set_timer(ctx)
        else:
            self._timer.clear()

    def _check(self, window: list[str]) -> Iterator[tuple[OutputTag, str] | str]:
        readings = [
            Sensor.model_validate_json(value, context=TRUSTED) for value in window
        ]
        records = check_window(self._checker, self._preprocessor, readings)
        for record in records:
            yield ANOMALY, record.model_dump_json()
        flagged = {record.device_id for record in records}
        for value, reading in zip(window, readings, strict=True):
            if reading.sensor_id not in flagged:
                yield value

    def _count_silence(self) -> Iterator[tuple[OutputTag, str]]:
        """Count this close for every sensor not down yet, including those that sent
        in the window it ends (see open)."""
        down_after = self._checker.settings.down_after_seconds
        for sensor_id, count in list(self._silent.items()):
            if count > self._max_silent:  # already reported
                continue
            self._silent.put(sensor_id, count + 1)
            if count + 1 > self._max_silent:
                silence = count * self._window_ms / 1000
                self._checker.fired(
                    Anomalies.SENSOR_IS_DOWN, sensor_id, silence, down_after
                )
                record = anomaly_record(sensor_id, Anomalies.SENSOR_IS_DOWN)
                yield ANOMALY, record.model_dump_json()

    def _set_timer(self, ctx: KeyedProcessFunction.Context) -> None:
        """A processing-time timer at the next window boundary."""
        now = ctx.timer_service().current_processing_time()
        # PyFlink declares no return type, so the type checker sees None, not int
        boundary = (now // self._window_ms + 1) * self._window_ms  # pyright: ignore
        ctx.timer_service().register_processing_time_timer(boundary)
        self._timer.update(boundary)
