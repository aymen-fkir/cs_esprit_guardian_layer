import json
from pathlib import Path
from typing import cast

from pyflink.datastream.functions import ProcessFunction
from urllib3.exceptions import ProtocolError

from guardian_layer.consumer_producer.kafka_consumer.jobs import raw_ingestor
from guardian_layer.consumer_producer.kafka_consumer.jobs.raw_ingestor import (
    InfluxDBSink,
    NormalizeJweRejection,
    ValidateRawReading,
    reading_to_point,
)
from guardian_layer.models.telemetry import TwinSensorReading


class MockContext:
    pass


def _context() -> ProcessFunction.Context:
    return cast(ProcessFunction.Context, MockContext())


def _reading(**overrides):
    payload = {
        "device_id": "sensor-1",
        "device_type": "temperature",
        "reading_id": "reading-42",
        "value": 21.5,
        "unit": "C",
        "ts": "2026-11-30T08:30:00.123456Z",
        "seq": 42,
        "location": {"zone": "north", "floor": 2},
    }
    return {**payload, **overrides}


def test_validate_raw_reading_routes_malformed_and_invalid_payloads():
    validator = ValidateRawReading()

    valid = list(validator.process_element(json.dumps(_reading()), _context()))
    assert len(valid) == 1
    assert isinstance(valid[0], str)
    assert TwinSensorReading.model_validate_json(valid[0]).reading_id == "reading-42"

    malformed = list(validator.process_element("{", _context()))
    assert isinstance(malformed[0], tuple)
    assert malformed[0][0].tag_id == "rejected"
    assert json.loads(malformed[0][1])["error_code"] == "E100_DESERIALIZE"

    invalid = list(
        validator.process_element(json.dumps({"device_id": "sensor-1"}), _context())
    )
    assert isinstance(invalid[0], tuple)
    assert invalid[0][0].tag_id == "rejected"
    assert json.loads(invalid[0][1])["error_code"] == "E300_SCHEMA"


def test_jwe_rejections_use_the_raw_ingestor_error_family():
    rejection = json.dumps({"error_code": "E151_JWE_DECRYPT_FAILED"})

    normalized = list(NormalizeJweRejection().process_element(rejection, _context()))

    assert json.loads(normalized[0])["error_code"] == "E200_JWE_DECRYPT_FAILED"


def test_reading_to_point_is_deterministic_and_preserves_reading_identity():
    reading = TwinSensorReading.model_validate(_reading())

    first = reading_to_point(reading).to_line_protocol()
    second = reading_to_point(reading).to_line_protocol()

    assert first == second
    assert "device_id=sensor-1" in first
    assert "reading_id=reading-42" in first
    assert "value=21.5" in first
    assert r'location="{\"floor\":2,\"zone\":\"north\"}"' in first


def test_influx_sink_retries_transport_errors_with_backoff(monkeypatch, tmp_path: Path):
    token_file = tmp_path / "influx-token"
    token_file.write_text("test-token", encoding="utf-8")
    sink = InfluxDBSink(
        token_file=str(token_file),
        max_attempts=3,
        initial_backoff_seconds=0.25,
    )
    sink.open(None)
    attempts = []
    delays = []

    def write(bucket, org, record):
        attempts.append(record.to_line_protocol())
        if len(attempts) == 1:
            raise ProtocolError("connection interrupted")

    monkeypatch.setattr(sink._write_api, "write", write)
    monkeypatch.setattr(raw_ingestor.time, "sleep", delays.append)
    sink.invoke(
        TwinSensorReading.model_validate(_reading()).model_dump_json(),
        _context(),
    )
    sink.close()

    assert len(attempts) == 2
    assert attempts[0] == attempts[1]
    assert delays == [0.25]
