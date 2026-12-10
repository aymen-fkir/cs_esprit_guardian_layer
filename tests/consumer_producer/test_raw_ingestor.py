"""Tests for the batched + Async I/O InfluxDB raw-telemetry ingestor."""

from __future__ import annotations

import gzip
import json
import logging
import sys
import threading
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import cast

import httpx
import pytest
from pyflink.common import Row, Types
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.functions import (
    KeyedProcessFunction,
    ProcessFunction,
    RuntimeContext,
)

from guardian_layer.consumer_producer.action_taker.rules import RepeatCounter, Rules
from guardian_layer.consumer_producer.action_taker.schema import DlqRecord
from guardian_layer.consumer_producer.kafka_consumer.jobs.raw_ingestor import (
    ERROR_CODE_INFLUX_TIMEOUT,
    ERROR_CODE_INFLUX_UNREACHABLE,
    ERROR_CODE_INFLUX_WRITE,
    SIGNAL_INFLUX_TIMEOUT,
    SIGNAL_INFLUX_UNREACHABLE,
    SIGNAL_INFLUX_WRITE_ERROR,
    AsyncInfluxHttpClient,
    InfluxAsyncProcessAdapter,
    InfluxAsyncWriter,
    InfluxBatcher,
    ValidateValidatedReading,
    build_pipeline,
    reading_to_point,
)
from guardian_layer.models.sensor import Sensor


class FakeList:
    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, value: str) -> None:
        self.items.append(value)

    def get(self) -> list[str]:
        return list(self.items)

    def clear(self) -> None:
        self.items.clear()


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

    def get_state(self, descriptor: object) -> FakeValue:
        return FakeValue()


class FakeKeyedContext:
    def __init__(self, key: str = "0") -> None:
        self.key = key
        self.now = 1_000
        self.registered: list[int] = []
        self.deleted: list[int] = []

    def get_current_key(self) -> str:
        return self.key

    def timer_service(self) -> FakeKeyedContext:
        return self

    def current_processing_time(self) -> int:
        return self.now

    def register_processing_time_timer(self, timestamp: int) -> None:
        self.registered.append(timestamp)

    def delete_processing_time_timer(self, timestamp: int) -> None:
        self.deleted.append(timestamp)


def _process_ctx() -> ProcessFunction.Context:
    return cast(ProcessFunction.Context, None)


def _keyed_ctx(ctx: FakeKeyedContext) -> KeyedProcessFunction.Context:
    return cast(KeyedProcessFunction.Context, ctx)


def _timer_ctx(ctx: FakeKeyedContext) -> KeyedProcessFunction.OnTimerContext:
    return cast(KeyedProcessFunction.OnTimerContext, ctx)


def _sensor(**overrides):
    payload = {
        "sensor_id": "sensor-1",
        "cluster_id": "water_level",
        "reading_id": "reading-42",
        "value": 5.5,
        "unit": "m",
        "timestamp": "2026-11-30T08:30:00.123456Z",
        "status": "ok",
        "metadata": {
            "lat": 36.8,
            "lon": 10.1,
            "packet_order": 42,
            "type": "water_level",
            "lower_range": 0.0,
            "upper_range": 12.0,
            "zone_id": "north",
        },
        "quality_flags": [],
    }
    return {**payload, **overrides}


def test_validate_validated_reading_emits_line_protocol_and_routes_invalid():
    validator = ValidateValidatedReading()

    valid = list(validator.process_element(json.dumps(_sensor()), _process_ctx()))
    assert len(valid) == 1
    assert isinstance(valid[0], str)
    assert valid[0].startswith("sensor_reading,")
    assert "sensor_id=sensor-1" in valid[0]
    assert "reading_id=reading-42" in valid[0]

    malformed = list(validator.process_element("{", _process_ctx()))
    assert isinstance(malformed[0], tuple)
    assert malformed[0][0].tag_id == "rejected"
    assert json.loads(malformed[0][1])["error_code"] == "E100_DESERIALIZE"

    non_object = list(validator.process_element("[]", _process_ctx()))
    assert isinstance(non_object[0], tuple)
    assert json.loads(non_object[0][1])["error_code"] == "E100_DESERIALIZE"

    missing_fields = list(
        validator.process_element(json.dumps({"sensor_id": "sensor-1"}), _process_ctx())
    )
    assert isinstance(missing_fields[0], tuple)
    assert missing_fields[0][0].tag_id == "rejected"
    assert json.loads(missing_fields[0][1])["error_code"] == "E300_SCHEMA"

    invalid_unit = list(
        validator.process_element(json.dumps(_sensor(unit="km")), _process_ctx())
    )
    assert isinstance(invalid_unit[0], tuple)
    assert json.loads(invalid_unit[0][1])["error_code"] == "E300_SCHEMA"


def test_reading_to_point_is_deterministic_and_preserves_sensor_fields():
    sensor = Sensor.model_validate(_sensor(value=15.0))  # triggers OUT_OF_RANGE flag

    first = reading_to_point(sensor).to_line_protocol()
    second = reading_to_point(sensor).to_line_protocol()

    assert first == second
    assert first.startswith("sensor_reading,")
    assert "sensor_id=sensor-1" in first
    assert "cluster_id=water_level" in first
    assert "reading_id=reading-42" in first
    assert "sensor_type=water_level" in first
    assert "zone_id=north" in first
    assert "value=15" in first
    assert "packet_order=42i" in first
    assert 'quality_flags="out_of_range"' in first


def test_influx_batcher_flushes_by_size_and_by_timer():
    batcher = InfluxBatcher(batch_size=3, flush_interval_ms=1000)
    batcher.open(cast(RuntimeContext, FakeRuntime()))
    ctx = FakeKeyedContext(key="shard-2")

    # First 2 elements buffer and register one processing-time timer
    assert list(batcher.process_element("line-1", _keyed_ctx(ctx))) == []
    assert list(batcher.process_element("line-2", _keyed_ctx(ctx))) == []
    assert ctx.registered == [2_000]

    # 3rd element hits batch_size -> flushes immediately and cancels timer
    flushed = list(batcher.process_element("line-3", _keyed_ctx(ctx)))
    assert flushed == [Row("shard-2", 3, "line-1\nline-2\nline-3")]
    assert ctx.deleted == [2_000]
    assert batcher._count.value() is None
    assert batcher._timer.value() is None

    # Next 1 element flushes when timer fires
    ctx.now = 3_000
    assert list(batcher.process_element("line-4", _keyed_ctx(ctx))) == []
    assert ctx.registered == [2_000, 4_000]

    timer_out = list(batcher.on_timer(4_000, _timer_ctx(ctx)))
    assert timer_out == [Row("shard-2", 1, "line-4")]
    assert list(batcher.on_timer(5_000, _timer_ctx(ctx))) == []


@pytest.mark.asyncio
async def test_influx_async_writer_resolves_env_compresses_gzip_and_retries(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    token_file = tmp_path / "influx-token"
    token_file.write_text("secret-token", encoding="utf-8")

    # Instantiate before setting env vars (simulates Flink client vs TaskManager split)
    writer = InfluxAsyncWriter()
    monkeypatch.setenv("INFLUXDB_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("INFLUXDB_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("INFLUXDB_INITIAL_BACKOFF_SECONDS", "0.25")
    monkeypatch.setenv("INFLUXDB_MAX_BACKOFF_SECONDS", "1.0")
    writer.open(cast(RuntimeContext, FakeRuntime()))

    attempts = 0
    delays: list[float] = []
    captured_payloads: list[str] = []

    async def fake_sleep(delay: float) -> None:
        delays.append(delay)

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.url.path == "/api/v2/write"
        assert request.url.params["org"] == "guardian"
        assert request.url.params["bucket"] == "telemetry"
        assert request.url.params["precision"] == "us"
        assert request.headers["Authorization"] == "Token secret-token"
        assert request.headers["Content-Encoding"] == "gzip"
        decompressed = gzip.decompress(request.content).decode("utf-8")
        captured_payloads.append(decompressed)
        if attempts == 1:
            raise httpx.ConnectError("connection interrupted")
        if attempts == 2:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(204)

    writer._client = AsyncInfluxHttpClient(
        "http://influxdb-test:8086",
        org="guardian",
        bucket="telemetry",
        token="secret-token",
        max_attempts=3,
        initial_backoff_seconds=0.25,
        max_backoff_seconds=1.0,
        http=httpx.AsyncClient(
            base_url="http://influxdb-test:8086",
            transport=httpx.MockTransport(handler),
        ),
        sleep=fake_sleep,
    )

    line1 = reading_to_point(Sensor.model_validate(_sensor())).to_line_protocol()
    line2 = reading_to_point(
        Sensor.model_validate(_sensor(reading_id="reading-43", value=6.0))
    ).to_line_protocol()
    batch = Row("0", 2, f"{line1}\n{line2}")

    result = await writer.async_invoke(batch)
    assert result == []
    assert attempts == 3
    assert delays == [0.25, 0.5]
    assert captured_payloads[-1] == f"{line1}\n{line2}"
    await writer._client.aclose()


@pytest.mark.asyncio
async def test_influx_async_writer_routes_failures_to_dlq_with_signal_and_reason(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    token_file = tmp_path / "influx-token"
    token_file.write_text("secret-token", encoding="utf-8")
    rules = Rules(RepeatCounter(threshold=5, window=timedelta(seconds=60)))

    async def no_sleep(_: float) -> None:
        return

    # 1. Exhausted 503 retries -> INFLUXDB_UNREACHABLE
    writer_503 = InfluxAsyncWriter(token_file=str(token_file), max_attempts=2)
    writer_503.open(cast(RuntimeContext, FakeRuntime()))
    writer_503._client = AsyncInfluxHttpClient(
        "http://influxdb-test:8086",
        org="guardian",
        bucket="telemetry",
        token="secret-token",
        max_attempts=2,
        initial_backoff_seconds=0.0,
        http=httpx.AsyncClient(
            base_url="http://influxdb-test:8086",
            transport=httpx.MockTransport(
                lambda _: httpx.Response(503, text="influx down")
            ),
        ),
        sleep=no_sleep,
    )

    # 2. Non-retryable 400 -> fail fast (1 attempt) -> INFLUXDB_WRITE_ERROR
    bad_attempts = 0

    def bad_handler(_: httpx.Request) -> httpx.Response:
        nonlocal bad_attempts
        bad_attempts += 1
        return httpx.Response(400, text="bad line protocol")

    writer_400 = InfluxAsyncWriter(token_file=str(token_file), max_attempts=3)
    writer_400.open(cast(RuntimeContext, FakeRuntime()))
    writer_400._client = AsyncInfluxHttpClient(
        "http://influxdb-test:8086",
        org="guardian",
        bucket="telemetry",
        token="secret-token",
        max_attempts=3,
        http=httpx.AsyncClient(
            base_url="http://influxdb-test:8086",
            transport=httpx.MockTransport(bad_handler),
        ),
        sleep=no_sleep,
    )

    batch = Row("shard-1", 2, "sensor_reading,sensor_id=s1 value=1.0 1000\nline-2")

    with caplog.at_level(logging.ERROR):
        out_503 = await writer_503.async_invoke(batch)
        out_400 = await writer_400.async_invoke(batch)
        out_timeout = writer_503.timeout(batch)

    await writer_503._client.aclose()
    await writer_400._client.aclose()

    assert bad_attempts == 1
    for raw_body, exp_signal, exp_code in (
        (out_503[0], SIGNAL_INFLUX_UNREACHABLE, ERROR_CODE_INFLUX_UNREACHABLE),
        (out_400[0], SIGNAL_INFLUX_WRITE_ERROR, ERROR_CODE_INFLUX_WRITE),
        (out_timeout[0], SIGNAL_INFLUX_TIMEOUT, ERROR_CODE_INFLUX_TIMEOUT),
    ):
        payload = json.loads(raw_body)
        assert payload["signal"] == exp_signal
        assert payload["error_code"] == exp_code
        assert payload["reason"]
        assert payload["raw"]["shard"] == "shard-1"
        assert payload["raw"]["batch_size"] == 2
        parsed = DlqRecord.model_validate_json(raw_body)
        assert rules.decide(parsed) == []

    error_logs = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
    assert {getattr(rec, "signal", None) for rec in error_logs} >= {
        SIGNAL_INFLUX_UNREACHABLE,
        SIGNAL_INFLUX_WRITE_ERROR,
        SIGNAL_INFLUX_TIMEOUT,
    }


def test_process_adapter_fallback_writes_gzipped_batch(tmp_path: Path):
    token_file = tmp_path / "influx-token"
    token_file.write_text("secret-token", encoding="utf-8")

    received: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = (
                gzip.decompress(raw).decode("utf-8")
                if self.headers.get("Content-Encoding") == "gzip"
                else raw.decode("utf-8")
            )
            received.append(body)
            self.send_response(204)
            self.end_headers()

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        adapter = InfluxAsyncProcessAdapter(
            InfluxAsyncWriter(
                url=f"http://127.0.0.1:{port}",
                org="guardian",
                bucket="telemetry",
                token_file=str(token_file),
            ),
            timeout_s=5.0,
        )
        adapter.open(cast(RuntimeContext, FakeRuntime()))
        try:
            out = list(
                adapter.process_element(
                    Row("0", 1, "sensor_reading,sensor_id=s1 value=1.0 1000"),
                    _process_ctx(),
                )
            )
        finally:
            adapter.close()
    finally:
        server.shutdown()
        server.server_close()

    assert out == []
    assert received == ["sensor_reading,sensor_id=s1 value=1.0 1000"]


def test_pipeline_executes_end_to_end_in_pyflink_with_batching_and_gzip(
    tmp_path: Path,
):
    token_file = tmp_path / "influx-token"
    token_file.write_text("test-token", encoding="utf-8")

    received: list[str] = []
    encodings: list[str | None] = []
    attempts = {"count": 0}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            encoding = self.headers.get("Content-Encoding")
            encodings.append(encoding)
            body = (
                gzip.decompress(raw).decode("utf-8")
                if encoding == "gzip"
                else raw.decode("utf-8")
            )
            attempts["count"] += 1
            if attempts["count"] == 1:
                self.send_response(503)
                self.end_headers()
                return
            received.append(body)
            self.send_response(204)
            self.end_headers()

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        env = StreamExecutionEnvironment.get_execution_environment()
        env.set_python_executable(sys.executable)
        env.set_parallelism(1)
        stream = env.from_collection(
            [
                json.dumps(_sensor(reading_id="reading-1", value=5.0)),
                json.dumps(_sensor(reading_id="reading-2", value=6.0)),
                json.dumps(_sensor(reading_id="reading-3", value=7.0)),
                "{bad-json",
            ],
            type_info=Types.STRING(),
        )
        writer = InfluxAsyncWriter(
            url=f"http://127.0.0.1:{port}",
            org="guardian",
            bucket="telemetry",
            token_file=str(token_file),
            max_attempts=3,
            initial_backoff_seconds=0.05,
            max_backoff_seconds=0.1,
        )
        build_pipeline(
            env,
            stream,
            writer=writer,
            batch_size=3,
            flush_interval_ms=1000,
            num_shards=1,
        )
        env.execute("test-validated-ingestor-batched")
    finally:
        server.shutdown()
        server.server_close()

    # All 3 valid readings arrived in ONE gzip-compressed batch (1 failed 503 + 1 retry)
    assert attempts["count"] == 2
    assert encodings == ["gzip", "gzip"]
    assert len(received) == 1
    lines = received[0].splitlines()
    assert len(lines) == 3
    assert any("reading_id=reading-1" in line for line in lines)
    assert any("reading_id=reading-2" in line for line in lines)
    assert any("reading_id=reading-3" in line for line in lines)
