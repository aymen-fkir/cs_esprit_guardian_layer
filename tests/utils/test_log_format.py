import json
import logging
import sys

from guardian_layer.utils.elastic import AsyncElasticSearchHandler
from guardian_layer.utils.log_format import JsonFormatter, record_document


def test_json_formatter_emits_one_object_per_line() -> None:
    rec = logging.makeLogRecord(
        {
            "name": "guardian_layer.x",
            "levelname": "ERROR",
            "levelno": 40,
            "msg": "boom %s",
            "args": ("1",),
            "sensor_id": "s1",
        }
    )
    out = JsonFormatter().format(rec)
    doc = json.loads(out)
    assert "\n" not in out and doc["message"] == "boom 1" and doc["level"] == "ERROR"
    assert doc["logger"] == "guardian_layer.x"
    assert json.loads(doc["context"]) == {"sensor_id": "s1"}
    assert doc["@timestamp"].endswith("+00:00")


def test_json_formatter_keeps_the_stack_trace_in_one_line() -> None:
    try:
        raise ValueError("bad")
    except ValueError:
        rec = logging.getLogger("t").makeRecord(
            "t", 40, __file__, 1, "x", (), sys.exc_info()
        )
    out = JsonFormatter().format(rec)
    assert "\n" not in out and "ValueError: bad" in json.loads(out)["exception"]


def test_elastic_handler_document_is_unchanged() -> None:
    rec = logging.makeLogRecord({"name": "n", "levelname": "INFO", "msg": "m", "k": 1})
    _, serialized = AsyncElasticSearchHandler._serialize_record(rec)
    assert json.loads(serialized) == record_document(rec)


def test_json_formatter_adds_the_caller_location() -> None:
    rec = logging.getLogger("t").makeRecord(
        "t", 20, "/app/src/guardian_layer/runner.py", 42, "x", (), None, func="step"
    )
    doc = json.loads(JsonFormatter().format(rec))
    assert (doc["module"], doc["function"], doc["line"]) == ("runner", "step", 42)
    # the Elasticsearch document keeps its four-field shape
    assert {"module", "function", "line"}.isdisjoint(record_document(rec))
