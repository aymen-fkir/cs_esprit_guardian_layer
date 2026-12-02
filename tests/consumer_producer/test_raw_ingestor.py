import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import cast

import pytest
from influxdb_client.rest import ApiException
from pyflink.common import Types
from pyflink.datastream import StreamExecutionEnvironment
from pyflink.datastream.functions import ProcessFunction
from urllib3.exceptions import ProtocolError

from guardian_layer.consumer_producer.kafka_consumer.jobs import raw_ingestor
from guardian_layer.consumer_producer.kafka_consumer.jobs.raw_ingestor import (
    InfluxDBWriter,
    ValidateValidatedReading,
    build_pipeline,
    reading_to_point,
)
from guardian_layer.models.sensor import Sensor


class MockContext:
    pass


def _context() -> ProcessFunction.Context:
    return cast(ProcessFunction.Context, MockContext())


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


def test_validate_validated_reading_routes_malformed_and_invalid_payloads():
    validator = ValidateValidatedReading()

    valid = list(validator.process_element(json.dumps(_sensor()), _context()))
    assert len(valid) == 1
    assert isinstance(valid[0], str)
    assert Sensor.model_validate_json(valid[0]).reading_id == "reading-42"

    malformed = list(validator.process_element("{", _context()))
    assert isinstance(malformed[0], tuple)
    assert malformed[0][0].tag_id == "rejected"
    assert json.loads(malformed[0][1])["error_code"] == "E100_DESERIALIZE"

    non_object = list(validator.process_element("[]", _context()))
    assert isinstance(non_object[0], tuple)
    assert json.loads(non_object[0][1])["error_code"] == "E100_DESERIALIZE"

    missing_fields = list(
        validator.process_element(json.dumps({"sensor_id": "sensor-1"}), _context())
    )
    assert isinstance(missing_fields[0], tuple)
    assert missing_fields[0][0].tag_id == "rejected"
    assert json.loads(missing_fields[0][1])["error_code"] == "E300_SCHEMA"

    invalid_unit = list(
        validator.process_element(json.dumps(_sensor(unit="km")), _context())
    )
    assert isinstance(invalid_unit[0], tuple)
    assert invalid_unit[0][0].tag_id == "rejected"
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


def test_influx_writer_resolves_env_in_open_and_retries_with_backoff(
    monkeypatch, tmp_path: Path
):
    token_file = tmp_path / "influx-token"
    token_file.write_text("test-token", encoding="utf-8")

    # Instantiate before setting env vars (simulates Flink client vs TaskManager split)
    writer = InfluxDBWriter()
    monkeypatch.setenv("INFLUXDB_TOKEN_FILE", str(token_file))
    monkeypatch.setenv("INFLUXDB_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("INFLUXDB_INITIAL_BACKOFF_SECONDS", "0.25")
    monkeypatch.setenv("INFLUXDB_MAX_BACKOFF_SECONDS", "1.0")
    writer.open(None)

    attempts = []
    delays = []

    def write(bucket, org, record):
        attempts.append(record.to_line_protocol())
        if len(attempts) == 1:
            raise ProtocolError("connection interrupted")
        if len(attempts) == 2:
            raise ApiException(status=503, reason="Service Unavailable")

    monkeypatch.setattr(writer._write_api, "write", write)
    monkeypatch.setattr(raw_ingestor.time, "sleep", delays.append)

    list(
        writer.process_element(
            Sensor.model_validate(_sensor()).model_dump_json(),
            _context(),
        )
    )
    assert len(attempts) == 3
    assert attempts[0] == attempts[1] == attempts[2]
    assert delays == [0.25, 0.5]

    # Non-retryable 4xx must fail immediately without backoff
    def write_bad_request(bucket, org, record):
        raise ApiException(status=400, reason="Bad Request")

    monkeypatch.setattr(writer._write_api, "write", write_bad_request)
    delays.clear()
    with pytest.raises(ApiException):
        list(
            writer.process_element(
                Sensor.model_validate(_sensor()).model_dump_json(),
                _context(),
            )
        )
    assert delays == []
    writer.close()


def test_pipeline_executes_end_to_end_in_pyflink(tmp_path: Path):
    token_file = tmp_path / "influx-token"
    token_file.write_text("test-token", encoding="utf-8")

    received: list[str] = []
    attempts = {"count": 0}

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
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
            [json.dumps(_sensor()), "{bad-json"],
            type_info=Types.STRING(),
        )
        writer = InfluxDBWriter(
            url=f"http://127.0.0.1:{port}",
            org="guardian",
            bucket="telemetry",
            token_file=str(token_file),
            max_attempts=3,
            initial_backoff_seconds=0.05,
            max_backoff_seconds=0.1,
        )
        build_pipeline(env, stream, writer=writer)
        env.execute("test-validated-ingestor")
    finally:
        server.shutdown()
        server.server_close()

    assert attempts["count"] == 2
    assert len(received) == 1
    assert "sensor_reading," in received[0]
    assert "sensor_id=sensor-1" in received[0]
    assert "reading_id=reading-42" in received[0]
