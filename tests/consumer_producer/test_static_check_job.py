"""The static-check job's operators (#164), without a Flink cluster: fake state."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from guardian_layer.ai.datasets.windows import process_window
from guardian_layer.consumer_producer.kafka_consumer.jobs.functions import REJECTED
from guardian_layer.consumer_producer.kafka_consumer.jobs.static_check import (
    ANOMALY,
    ParseSensor,
    StaticCheckWindow,
    spoof_features,
)
from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.pipelines.preprocess import PreProcess
from guardian_layer.utils.schema import Metadata, Sensor


class FakeList:
    def __init__(self):
        self.items = []

    def add(self, value):
        self.items.append(value)

    def get(self):
        return list(self.items)

    def clear(self):
        self.items.clear()


class FakeMap(dict):
    def contains(self, key):
        return key in self

    def put(self, key, value):
        self[key] = value


class FakeValue:
    def __init__(self):
        self.current = None

    def value(self):
        return self.current

    def update(self, value):
        self.current = value

    def clear(self):
        self.current = None


class FakeRuntime:
    def get_list_state(self, descriptor):
        return FakeList()

    def get_map_state(self, descriptor):
        return FakeMap()

    def get_state(self, descriptor):
        return FakeValue()


class FakeContext:
    def __init__(self):
        self.now = 1_000
        self.timers = []

    def timer_service(self):
        return self

    def current_processing_time(self):
        return self.now

    def register_processing_time_timer(self, timestamp):
        self.timers.append(timestamp)


def reading(sensor_id: str, value: float, order: int = 0) -> Sensor:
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
            lower_range=0.0,
            upper_range=12.0,
        ),
    )


def operator() -> tuple[StaticCheckWindow, FakeContext]:
    window = StaticCheckWindow(window_seconds=20)
    window.open(FakeRuntime())
    return window, FakeContext()


def tick(window: StaticCheckWindow, context: FakeContext) -> tuple[list, list]:
    """Close one window: (anomaly records, readings for model-verification)."""
    context.now += 20_000
    out = list(window.on_timer(context.now, context))
    anomalies = [json.loads(item[1]) for item in out if isinstance(item, tuple)]
    clean = [json.loads(item) for item in out if isinstance(item, str)]
    return anomalies, clean


def send(window: StaticCheckWindow, context: FakeContext, sensor: Sensor) -> list:
    return list(window.process_element(sensor.model_dump_json(), context))


def test_spoof_features_match_process_window():
    preprocessor = PreProcess()
    readings = [
        reading(f"s{sensor}", 1.0 + sensor + 0.1 * order, order)
        for sensor in range(6)
        for order in range(5)
    ]
    full = process_window(preprocessor, Decompose(), preprocessor.method, readings)

    features = spoof_features(preprocessor, readings)

    assert features.keys() == full.keys()
    for sensor_id, row in features.items():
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
    ((tag, body),) = list(ParseSensor().process_element(raw, None))

    assert tag is REJECTED
    assert json.loads(body)["error_code"] == code


def test_future_timestamp_is_a_schema_error():
    payload = reading("s1", 5.0).model_dump(mode="json")
    payload["timestamp"] = (datetime.now(UTC) + timedelta(days=1)).isoformat()

    ((tag, body),) = list(ParseSensor().process_element(json.dumps(payload), None))

    assert tag is REJECTED
    assert json.loads(body)["error_code"] == "E300_SCHEMA"


def test_valid_input_passes_unchanged():
    raw = reading("s1", 5.0).model_dump_json()

    assert list(ParseSensor().process_element(raw, None)) == [raw]


def test_window_splits_anomalies_from_clean_readings():
    window, context = operator()
    for sensor in range(5):
        send(window, context, reading(f"ok{sensor}", 3.0))
    send(window, context, reading("bad", 12.5))

    anomalies, clean = tick(window, context)

    assert {(a["device_id"], a["label"], a["reading_id"]) for a in anomalies} == {
        ("bad", "out_of_range", "r-bad-0"),
        ("bad", "spoofed_data", None),
    }
    assert sorted(r["sensor_id"] for r in clean) == [f"ok{i}" for i in range(5)]


def test_spoofed_sensor_inside_its_range_is_flagged():
    window, context = operator()
    for sensor in range(5):
        send(window, context, reading(f"ok{sensor}", 3.0))
    send(window, context, reading("spoofed", 7.0))

    anomalies, clean = tick(window, context)

    assert [(a["device_id"], a["label"]) for a in anomalies] == [
        ("spoofed", "spoofed_data")
    ]
    assert len(clean) == 5


def test_silent_sensor_is_reported_once_then_recovers():
    window, context = operator()
    assert send(window, context, reading("s1", 5.0)) == []
    assert context.timers == [20_000]

    # silence of 60 s to 80 s: the 4th window close after its last reading
    per_tick = [tick(window, context)[0] for _ in range(4)]

    assert per_tick[:3] == [[], [], []]
    assert [(a["device_id"], a["label"]) for a in per_tick[3]] == [
        ("s1", "sensor_is_down")
    ]
    # every sensor of the cluster is down: no more timers
    assert window._timer.value() is None

    ((tag, body),) = send(window, context, reading("s1", 5.0, order=1))

    assert tag is ANOMALY
    assert json.loads(body)["label"] is None
    assert window._timer.value() is not None


def test_live_sensor_keeps_ticking_and_is_never_reported_down():
    window, context = operator()
    for order in range(8):
        send(window, context, reading("s1", 5.0, order))
        anomalies, clean = tick(window, context)
        assert anomalies == []
        assert len(clean) == 1
