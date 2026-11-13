import asyncio
import importlib
from types import ModuleType

import pytest


@pytest.fixture(scope="module")
def producer(tmp_path_factory: pytest.TempPathFactory) -> tuple[ModuleType, ModuleType]:
    # the producer reads its settings on import and needs a Kafka password file
    secret = tmp_path_factory.mktemp("kafka") / "password.txt"
    secret.write_text("test-password")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KAFKA_PASSWORD", str(secret))
        main = importlib.import_module(
            "guardian_layer.consumer_producer.kafka_producer.main"
        )
        synchronizer = importlib.import_module(
            "guardian_layer.consumer_producer.kafka_producer.synchronizer"
        )
    return main, synchronizer


def test_error_message_joins_an_exception_group(producer):
    main, _ = producer
    group = ExceptionGroup("outer", [ValueError("a"), KeyError("b")])
    assert main._extract_error_message(group) == "a; 'b'"


def test_error_message_names_an_empty_exception(producer):
    main, _ = producer
    assert main._extract_error_message(RuntimeError()) == "RuntimeError"


def test_call_without_a_tool_raises(producer, tmp_path):
    _, synchronizer = producer
    sync = synchronizer.DeviceMetadataSynchronizer(
        cache_path=str(tmp_path / "cache.json")
    )
    with pytest.raises(ValueError, match="call_tool must be provided"):
        asyncio.run(sync._call("list_devices", {}))
