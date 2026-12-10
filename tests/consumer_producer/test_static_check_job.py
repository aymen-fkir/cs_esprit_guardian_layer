"""The static-check job's operators (#164), without a Flink cluster: fake state."""

import json
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest
from pyflink.common import Row
from pyflink.datastream.functions import (
    KeyedProcessFunction,
    ProcessFunction,
    RuntimeContext,
)

from guardian_layer.ai.datasets.windows import process_window
from guardian_layer.consumer_producer.action_taker.schema import (
    AnomalyRecord as ActionTakerRecord,
)
from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import (
    ANOMALY,
    ParseSensor,
    StaticCheckWindow,
    anomaly_record,
    check_window,
)
from guardian_layer.consumer_producer.kafka_consumer.shared.dlq import REJECTED
from guardian_layer.consumer_producer.kafka_consumer.shared.kafka import (
    keyed_kafka_descriptor,
)
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.pipelines.static_check import StaticCheck
from guardian_layer.utils.schema import Anomalies, Metadata, Sensor


class FakeList:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, value: str) -> None:
        self.items.append(value)

    def get(self) -> list[str]:
        return list(self.items)

    def clear(self) -> None:
        self.items.clear()


class FakeMap(dict[Any, Any]):
    def contains(self, key: Any) -> bool:
        return key in self

    def put(self, key: Any, value: Any) -> None:
        self[key] = value

    def remove(self, key: Any) -> None:
        self.pop(key, None)


class FakeValue:
    def __init__(self) -> None:
        self.current: int | None = None

    def value(self) -> int | None:
        return self.current

    def update(self, value: int) -> None:
        self.current = value

    def clear(self) -> None:
        self.current = None


class FakeRuntime:
    def get_list_state(self, descriptor: object) -> FakeList:
        return FakeList()

    def get_map_state(self, descriptor: object) -> FakeMap:
        return FakeMap()

    def get_state(self, descriptor: object) -> FakeValue:
        return FakeValue()


class FakeContext:
    def __init__(self) -> None:
        self.now = 1_000
        self.timers: list[int] = []

    def timer_service(self) -> "FakeContext":
        return self

    def current_processing_time(self) -> int:
        return self.now

    def register_processing_time_timer(self, timestamp: int) -> None:
        self.timers.append(timestamp)


def parse_ctx() -> ProcessFunction.Context:
    return cast(ProcessFunction.Context, None)


def element_ctx(context: FakeContext) -> KeyedProcessFunction.Context:
    return cast(KeyedProcessFunction.Context, context)


def timer_ctx(context: FakeContext) -> KeyedProcessFunction.OnTimerContext:
    return cast(KeyedProcessFunction.OnTimerContext, context)


def reading(
    sensor_id: str, value: float, order: int = 0, ranged: bool = True
) -> Sensor:
    """A water level reading; ``ranged=False`` leaves out the metadata range."""
    return Sensor(
        sensor_id=sensor_id,
        cluster_id="water_level",
        value=value,
        unit="m",
        timestamp=datetime.now(UTC) - timedelta(seconds=60 - order),
        reading_id=f"r-{sensor_id}-{order}",
        metadata=Metadata(
            lat=36.8,
            lon=10.3,
            packet_order=order,
            type="water_level",
            lower_range=0.0 if ranged else None,
            upper_range=12.0 if ranged else None,
        ),
    )


def operator() -> tuple[StaticCheckWindow, FakeContext]:
    window = StaticCheckWindow(window_seconds=20)
    window.open(cast(RuntimeContext, FakeRuntime()))
    return window, FakeContext()


def tick(
    window: StaticCheckWindow, context: FakeContext
) -> tuple[list[tuple[str, dict]], list[tuple[str, dict]]]:
    """Close one window: (keyed anomalies, keyed clean readings)."""
    context.now += 20_000
    out = list(window.on_timer(context.now, timer_ctx(context)))
    anomalies = [
        (cast(str, item[1][0]), json.loads(cast(str, item[1][1])))
        for item in out
        if isinstance(item, tuple) and item[0] is ANOMALY
    ]
    clean = [
        (cast(str, item[0]), json.loads(cast(str, item[1])))
        for item in out
        if isinstance(item, Row)
    ]
    return anomalies, clean


def send(window: StaticCheckWindow, context: FakeContext, sensor: Sensor) -> list:
    row = Row(
        sensor.cluster_id,
        sensor.sensor_id,
        sensor.reading_id,
        sensor.model_dump_json(),
    )
    return list(window.process_element(row, element_ctx(context)))


def test_spatial_window_features_match_process_window():
    preprocessor = PreProcess()
    readings = [
        reading(f"s{sensor}", 1.0 + sensor + 0.1 * order, order)
        for sensor in range(6)
        for order in range(5)
    ]
    full = process_window(preprocessor, Decompose(), preprocessor.method, readings)

    deltas = preprocessor.spatial_window_features(readings)

    assert deltas.keys() == full.keys()
    for sensor_id, row in deltas.items():
        assert row == {key: full[sensor_id][key] for key in row}


@pytest.mark.parametrize(
    ("raw", "code"),
    [
        ("not json", "E100_DESERIALIZE"),
        ("[1, 2]", "E100_DESERIALIZE"),
        ('{"sensor_id": "s1"}', "E300_SCHEMA"),
    ],
)
def test_bad_input_goes_to_dlq(raw: str, code: str):
    out = list(ParseSensor().process_element(raw, parse_ctx()))
    assert len(out) == 1
    item = out[0]
    assert isinstance(item, tuple)
    tag, body = item

    assert tag is REJECTED
    assert json.loads(body)["error_code"] == code


def test_future_timestamp_is_a_schema_error():
    payload = reading("s1", 5.0).model_dump(mode="json")
    payload["timestamp"] = (datetime.now(UTC) + timedelta(days=1)).isoformat()

    out = list(ParseSensor().process_element(json.dumps(payload), parse_ctx()))
    assert len(out) == 1
    item = out[0]
    assert isinstance(item, tuple)
    tag, body = item

    assert tag is REJECTED
    assert json.loads(body)["error_code"] == "E300_SCHEMA"


def test_valid_input_emits_keyed_row_with_unchanged_json():
    sensor = reading("s1", 5.0)
    raw = sensor.model_dump_json()

    assert list(ParseSensor().process_element(raw, parse_ctx())) == [
        Row(sensor.cluster_id, sensor.sensor_id, sensor.reading_id, raw)
    ]


def test_window_splits_anomalies_from_clean_readings():
    window, context = operator()
    for sensor in range(5):
        send(window, context, reading(f"ok{sensor}", 3.0))
    send(window, context, reading("bad", 12.5))

    anomalies, clean = tick(window, context)

    assert {(k, a["device_id"], a["label"], a["reading_id"]) for k, a in anomalies} == {
        ("bad", "bad", "out_of_range", "r-bad-0"),
        ("bad", "bad", "spoofed_data", None),
    }
    assert sorted((k, r["sensor_id"]) for k, r in clean) == [
        (f"ok{i}", f"ok{i}") for i in range(5)
    ]


@pytest.mark.parametrize("ranged", [True, False])
def test_spoofed_sensor_inside_its_range_is_flagged(ranged: bool):
    # without a metadata range, water_level's type rule (0 to 12 m) is the range
    window, context = operator()
    for sensor in range(5):
        send(window, context, reading(f"ok{sensor}", 3.0, ranged=ranged))
    send(window, context, reading("spoofed", 7.0, ranged=ranged))

    anomalies, clean = tick(window, context)

    assert [(k, a["device_id"], a["label"]) for k, a in anomalies] == [
        ("spoofed", "spoofed", "spoofed_data")
    ]
    assert len(clean) == 5


def test_out_of_range_never_names_a_non_finite_reading():
    nan = Sensor.model_validate(
        {**reading("s1", 5.0).model_dump(), "value": float("nan")},
        context={"trusted": True},  # the validator would reject a NaN
    )

    records = check_window(StaticCheck(), PreProcess(), [nan, reading("s1", 13.0, 1)])

    assert [(r.label, r.reading_id) for r in records] == [
        (Anomalies.OUT_OF_RANGE, "r-s1-1")
    ]


def test_silent_sensor_is_reported_once_then_recovers():
    window, context = operator()
    assert send(window, context, reading("s1", 5.0)) == []
    assert context.timers == [20_000]

    # silence of 60 s to 80 s: the 4th window close after its last reading
    per_tick = [tick(window, context)[0] for _ in range(4)]

    assert per_tick[:3] == [[], [], []]
    assert [(k, a["device_id"], a["label"]) for k, a in per_tick[3]] == [
        ("s1", "s1", "sensor_is_down")
    ]
    # every sensor of the cluster is down: no more timers
    assert window._timer.value() is None

    ((tag, row),) = send(window, context, reading("s1", 5.0, order=1))

    assert tag is ANOMALY
    assert row[0] == "s1"
    assert json.loads(row[1])["label"] is None
    assert window._timer.value() is not None


def test_reading_just_before_a_close_still_waits_the_full_silence():
    window, context = operator()
    context.now = 19_999  # 1 ms before the first close, at 20 s
    send(window, context, reading("s1", 5.0))

    down_at = []
    for close in (20_000, 40_000, 60_000, 80_000):
        context.now = close
        if any(
            isinstance(item, tuple)
            for item in window.on_timer(close, timer_ctx(context))
        ):
            down_at.append(close)

    # reported at the 80 s close: 60.001 s after the reading, never earlier
    assert down_at == [80_000]


def test_live_sensor_keeps_ticking_and_is_never_reported_down():
    window, context = operator()
    for order in range(8):
        send(window, context, reading("s1", 5.0, order))
        anomalies, clean = tick(window, context)
        assert anomalies == []
        assert len(clean) == 1


@pytest.mark.parametrize("label", [Anomalies.OUT_OF_RANGE, None])
def test_action_taker_reads_the_anomaly_record(label: Anomalies | None):
    record = anomaly_record("s1", label, "r-s1-0")

    parsed = ActionTakerRecord.model_validate_json(record.model_dump_json())

    assert parsed.model_dump() == record.model_dump()


def test_keyed_kafka_descriptor_uses_raw_key_and_at_least_once():
    descriptor = keyed_kafka_descriptor("telemetry-anomaly")
    options = descriptor.get_options()

    assert options["connector"] == "kafka"
    assert options["topic"] == "telemetry-anomaly"
    assert options["key.format"] == "raw"
    assert options["key.fields"] == "kafka_key"
    assert options["value.format"] == "raw"
    assert options["value.fields-include"] == "EXCEPT_KEY"
    assert options["sink.delivery-guarantee"] == "at-least-once"


def test_sliding_window_retains_trailing_20s_skips_idle_and_emits_batch():
    window = StaticCheckWindow(
        window_seconds=20,
        slide_seconds=5,
        emit_window_batches=True,
    )
    window.open(cast(RuntimeContext, FakeRuntime()))
    ctx = FakeContext()

    # Slide 1 (0..5s): 5 clean readings at t=1s
    ctx.now = 1_000
    for i in range(5):
        send(window, ctx, reading(f"ok{i}", 3.0, order=0))
    assert ctx.timers == [5_000]

    ctx.now = 5_000
    out1 = list(window.on_timer(5_000, timer_ctx(ctx)))
    batches1 = [json.loads(cast(str, row[1])) for row in out1 if isinstance(row, Row)]
    assert len(batches1) == 1
    assert batches1[0]["schema"] == "window_batch_v1"
    assert batches1[0]["cluster_id"] == "water_level"
    assert batches1[0]["window_seconds"] == 20
    assert len(batches1[0]["readings"]) == 5

    # Slide 2 (5..10s): idle -> must not re-emit stale readings
    ctx.now = 10_000
    out2 = list(window.on_timer(10_000, timer_ctx(ctx)))
    batches2 = [row for row in out2 if isinstance(row, Row)]
    assert batches2 == []

    # Slide 3 (10..15s): 1 new reading -> trailing 20s window has all 6 readings
    ctx.now = 12_000
    send(window, ctx, reading("ok0", 3.1, order=1))
    ctx.now = 15_000
    out3 = list(window.on_timer(15_000, timer_ctx(ctx)))
    batches3 = [json.loads(cast(str, row[1])) for row in out3 if isinstance(row, Row)]
    assert len(batches3) == 1
    assert len(batches3[0]["readings"]) == 6

    # Slide 5 (20..25s): cutoff=5_000 drops the 5 readings from t=1_000
    ctx.now = 20_000
    list(window.on_timer(20_000, timer_ctx(ctx)))
    ctx.now = 22_000
    send(window, ctx, reading("ok0", 3.2, order=2))
    ctx.now = 25_000
    out5 = list(window.on_timer(25_000, timer_ctx(ctx)))
    batches5 = [json.loads(cast(str, row[1])) for row in out5 if isinstance(row, Row)]
    assert len(batches5) == 1
    assert len(batches5[0]["readings"]) == 2


def test_sliding_window_liveness_waits_full_down_after_seconds():
    window = StaticCheckWindow(window_seconds=20, slide_seconds=5)
    window.open(cast(RuntimeContext, FakeRuntime()))
    ctx = FakeContext()
    ctx.now = 4_999
    send(window, ctx, reading("s1", 5.0))

    down_at = []
    for close in range(5_000, 75_000, 5_000):
        ctx.now = close
        out = list(window.on_timer(close, timer_ctx(ctx)))
        if any(isinstance(item, tuple) for item in out):
            down_at.append(close)

    # 60 s down_after_seconds / 5 s slide -> 13th close at 65_000 ms (60.001 s silence)
    assert down_at == [65_000]


def test_bucketed_sliding_window_avoids_list_rewrite_and_recovers_cold_cache():
    window = StaticCheckWindow(
        window_seconds=20,
        slide_seconds=5,
        emit_window_batches=True,
    )
    window.open(cast(RuntimeContext, FakeRuntime()))
    ctx = FakeContext()

    # Slide 1 (t=1s) + one future reading queued ahead at t=6s
    ctx.now = 1_000
    for i in range(4):
        send(window, ctx, reading(f"ok{i}", 3.0, order=0))
    ctx.now = 6_000
    send(window, ctx, reading("ok0", 3.1, order=1))

    ctx.now = 5_000
    out1 = list(window.on_timer(5_000, timer_ctx(ctx)))
    batches1 = [json.loads(cast(str, row[1])) for row in out1 if isinstance(row, Row)]
    assert len(batches1) == 1
    assert len(batches1[0]["readings"]) == 4
    # Pending ListState must stay empty (kept readings live in _buckets MapState)
    assert cast(FakeList, window._readings).items == []
    assert set(cast(FakeMap, window._buckets).keys()) == {5_000, 10_000}

    # Simulate TaskManager cold restart: drop in-memory parsed cache, keep Flink state
    window._parsed_cache.clear()

    # Slide 2 (t=8s): add another reading to bucket 10_000 -> merges with t=6s reading
    ctx.now = 8_000
    send(window, ctx, reading("ok1", 3.2, order=1))
    ctx.now = 10_000
    out2 = list(window.on_timer(10_000, timer_ctx(ctx)))
    batches2 = [json.loads(cast(str, row[1])) for row in out2 if isinstance(row, Row)]
    assert len(batches2) == 1
    assert len(batches2[0]["readings"]) == 6
    assert set(batches2[0]["new_reading_ids"]) == {"r-ok0-1", "r-ok1-1"}

    # Advance to t=25s -> bucket 5_000 (cutoff=5_000) is evicted from both state & cache
    for close in (15_000, 20_000, 25_000):
        ctx.now = close
        list(window.on_timer(close, timer_ctx(ctx)))
    assert 5_000 not in cast(FakeMap, window._buckets)
    assert ("__default__", 5_000) not in window._parsed_cache
    assert 10_000 in cast(FakeMap, window._buckets)
