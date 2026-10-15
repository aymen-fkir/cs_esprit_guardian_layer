import json
import threading
from typing import Any

from guardian_layer.logger import (
    configure,
    get_logger,
    is_enabled,
)


def test_logger_module_exports_and_can_be_configured() -> None:
    configure("debug")
    logger = get_logger("tests.logger")

    assert logger is not None
    assert is_enabled() is True

    configure("off")
    assert is_enabled() is False


def test_application_logs_are_sent_to_elasticsearch_async(
    monkeypatch: Any,
) -> None:
    sent = threading.Event()
    captured: dict[str, Any] = {}

    class Response:
        def __enter__(self) -> "Response":
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return b'{"errors": false}'

    def fake_urlopen(request: Any, timeout: float) -> Response:
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["body"] = request.data.decode("utf-8")
        sent.set()
        return Response()

    monkeypatch.setenv("GUARDIAN_ELASTICSEARCH_URL", "http://localhost:9200")
    monkeypatch.setattr(
        "guardian_layer.utils.logger.urllib_request.urlopen", fake_urlopen
    )
    configure("INFO")

    try:
        get_logger("guardian_layer.test_service").info(
            "reading batch persisted",
            table="raw_readings",
            row_count=3,
        )

        assert sent.wait(timeout=2)
        action, document = captured["body"].splitlines()
        assert json.loads(action) == {"index": {"_index": "guardian-logs"}}
        payload = json.loads(document)
        assert payload["message"].endswith("reading batch persisted")
        assert payload["context"] == {"table": "raw_readings", "row_count": 3}
        assert captured["url"] == "http://localhost:9200/guardian-logs/_bulk"
        assert captured["timeout"] == 2
    finally:
        configure("off")
