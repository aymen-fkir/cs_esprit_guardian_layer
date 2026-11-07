import json
import logging
import threading
from pathlib import Path
from typing import Any

from guardian_layer.utils import (
    configure,
    get_logger,
    is_enabled,
)
from guardian_layer.utils.config import ElasticsearchSettings
from guardian_layer.utils.elastic import AsyncElasticSearchHandler

MOCK_API_KEY = "test-encoded-api-key"


def configure_elasticsearch_files(monkeypatch: Any, tmp_path: Path) -> None:
    api_key_file = tmp_path / "elasticsearch_api_key.txt"
    ca_cert_file = tmp_path / "http_ca.crt"

    api_key_file.write_text(MOCK_API_KEY, encoding="utf-8")
    ca_cert_file.write_text("test-ca-certificate", encoding="utf-8")

    monkeypatch.setenv("ELASTICSEARCH_API_KEY_FILE", str(api_key_file))
    monkeypatch.setenv("ELASTICSEARCH_CA_CERT", str(ca_cert_file))


def test_logger_module_exports_and_can_be_configured(
    monkeypatch: Any,
) -> None:
    monkeypatch.delenv("GUARDIAN_ELASTICSEARCH_URL", raising=False)
    monkeypatch.delenv("ELASTICSEARCH_API_KEY_FILE", raising=False)
    monkeypatch.delenv("ELASTICSEARCH_CA_CERT", raising=False)

    configure("debug")
    logger = get_logger("tests.logger")

    assert logger is not None
    assert is_enabled() is True

    configure("off")
    assert is_enabled() is False


def test_application_logs_are_sent_to_elasticsearch_async(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    sent = threading.Event()
    captured: dict[str, Any] = {}

    class Response:
        status_code = 200

        def json(self) -> dict[str, bool]:
            return {"errors": False}

        def raise_for_status(self) -> None:
            return None

    def fake_post(url: str, **kwargs: Any) -> Response:
        captured["url"] = url
        captured["kwargs"] = kwargs
        captured["body"] = kwargs["content"]
        sent.set()
        return Response()

    settings = ElasticsearchSettings(
        url="https://localhost:9200",
        batch_window_seconds=0,
        retry_backoff_seconds=0,
    )

    configure_elasticsearch_files(monkeypatch, tmp_path)
    monkeypatch.setattr(
        "guardian_layer.utils.elastic.httpx.post",
        fake_post,
    )

    handler = AsyncElasticSearchHandler(settings)
    assert handler._worker is None

    record = logging.LogRecord(
        "guardian_layer.test_service",
        logging.INFO,
        __file__,
        1,
        "reading batch persisted",
        (),
        None,
    )
    record.table = "raw_readings"
    record.row_count = 3
    handler.emit(record)

    try:
        assert sent.wait(timeout=2)
        handler.flush()

        action, document = captured["body"].splitlines()

        assert json.loads(action)["index"]["_index"] == "guardian-logs"
        assert json.loads(action)["index"]["_id"]

        payload = json.loads(document)

        assert payload["message"] == "reading batch persisted"
        assert json.loads(payload["context"]) == {
            "row_count": 3,
            "table": "raw_readings",
        }
        assert payload["@timestamp"]

        assert captured["url"] == "https://localhost:9200/_bulk"
        assert captured["kwargs"]["headers"]["Authorization"] == (
            f"ApiKey {MOCK_API_KEY}"
        )
        assert captured["kwargs"]["verify"] == str(
            tmp_path / "http_ca.crt"
        )
        assert captured["kwargs"]["timeout"] == (
            settings.request_timeout_seconds
        )
    finally:
        handler.close()


def test_elasticsearch_handler_retries_transient_responses(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    attempts: list[str] = []

    class Response:
        def __init__(self, status_code: int) -> None:
            self.status_code = status_code

        def json(self) -> dict[str, bool]:
            return {"errors": False}

        def raise_for_status(self) -> None:
            return None

    def fake_post(url: str, **kwargs: Any) -> Response:
        attempts.append(url)
        return Response(503 if len(attempts) == 1 else 200)

    configure_elasticsearch_files(monkeypatch, tmp_path)

    monkeypatch.setattr(
        "guardian_layer.utils.elastic.httpx.post",
        fake_post,
    )

    handler = AsyncElasticSearchHandler(
        ElasticsearchSettings(
            url="https://localhost:9200",
            retry_backoff_seconds=0,
            batch_window_seconds=0,
        )
    )

    record = logging.LogRecord(
        "guardian_layer.retry",
        logging.ERROR,
        __file__,
        1,
        "x",
        (),
        None,
    )
    handler.emit(record)

    try:
        handler.flush()
        assert len(attempts) == 2
        assert handler.dropped_records == 0
    finally:
        handler.close()


def test_elasticsearch_handler_requires_api_key_file(
    monkeypatch: Any,
) -> None:
    monkeypatch.delenv("ELASTICSEARCH_API_KEY_FILE", raising=False)
    monkeypatch.setenv("ELASTICSEARCH_CA_CERT", "unused.crt")

    try:
        AsyncElasticSearchHandler(
            ElasticsearchSettings(url="https://localhost:9200")
        )
    except ValueError as exc:
        assert "ELASTICSEARCH_API_KEY_FILE" in str(exc)
    else:
        raise AssertionError("Expected missing API key file to fail")


def test_elasticsearch_handler_requires_ca_certificate(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    api_key_file = tmp_path / "api_key.txt"
    api_key_file.write_text(MOCK_API_KEY, encoding="utf-8")

    monkeypatch.setenv("ELASTICSEARCH_API_KEY_FILE", str(api_key_file))
    monkeypatch.delenv("ELASTICSEARCH_CA_CERT", raising=False)

    try:
        AsyncElasticSearchHandler(
            ElasticsearchSettings(url="https://localhost:9200")
        )
    except ValueError as exc:
        assert "ELASTICSEARCH_CA_CERT" in str(exc)
    else:
        raise AssertionError("Expected missing CA certificate to fail")


def test_elasticsearch_handler_rejects_empty_api_key(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    api_key_file = tmp_path / "api_key.txt"
    ca_cert_file = tmp_path / "http_ca.crt"

    api_key_file.write_text("", encoding="utf-8")
    ca_cert_file.write_text("test-ca-certificate", encoding="utf-8")

    monkeypatch.setenv("ELASTICSEARCH_API_KEY_FILE", str(api_key_file))
    monkeypatch.setenv("ELASTICSEARCH_CA_CERT", str(ca_cert_file))

    try:
        AsyncElasticSearchHandler(
            ElasticsearchSettings(url="https://localhost:9200")
        )
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("Expected empty API key to fail")


def test_close_flushes_queued_records_and_joins_worker(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    sent = threading.Event()

    class Response:
        status_code = 200

        def json(self) -> dict[str, bool]:
            return {"errors": False}

        def raise_for_status(self) -> None:
            return None

    def fake_post(url: str, **kwargs: Any) -> Response:
        sent.set()
        return Response()

    configure_elasticsearch_files(monkeypatch, tmp_path)

    monkeypatch.setattr(
        "guardian_layer.utils.elastic.httpx.post",
        fake_post,
    )

    handler = AsyncElasticSearchHandler(
        ElasticsearchSettings(
            url="https://localhost:9200",
            batch_window_seconds=0,
        )
    )

    record = logging.LogRecord(
        "guardian_layer.shutdown",
        logging.INFO,
        __file__,
        1,
        "final",
        (),
        None,
    )
    handler.emit(record)
    worker = handler._worker

    handler.close()

    assert sent.is_set()
    assert worker is not None and not worker.is_alive()
    assert handler._queue.unfinished_tasks == 0
