import queue
import threading
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from guardian_layer.managers.buffer_manger import BufferManager
from guardian_layer.utils.schema import (
    Ack,
    Buffer,
    Component,
    Metadata,
    Sensor,
    Status,
)


@pytest.fixture
def manager():
    return BufferManager()


@pytest.fixture
def sensor():
    return Sensor(
        sensor_id="sensor-1",
        cluster_id="temperature",
        value=25.0,
        unit="C",
        timestamp=datetime.now(UTC),
        metadata=Metadata(
            lat=36.8,
            lon=10.18,
            packet_order=1,
            type="temperature",
            lower_range=-20,
            upper_range=60,
        ),
    )


def test_initialization(manager):
    assert manager.buffers == {}
    assert isinstance(manager.flush_queue, queue.Queue)


def test_custom_queue():
    flush_queue = queue.Queue()
    manager = BufferManager(flush_queue)

    assert manager.flush_queue is flush_queue


def test_validate_missing_buffer(manager):
    ack = manager.validate("unknown")

    assert isinstance(ack, Ack)
    assert ack.status == Status.FAILED
    assert not ack.ok
    assert ack.sender == Component.BUFFER
    assert ack.receiver == Component.CLUSTER
    assert ack.detail == "Buffer unknown not found"


def test_validate_existing_buffer(manager, sensor):
    manager.create(sensor)

    ack = manager.validate(sensor.sensor_id)

    assert ack.ok
    assert ack.status == Status.SUCCESS
    assert ack.detail == "Buffer sensor-1 exists"


def test_create_buffer(manager, sensor):
    buffer = manager.create(sensor)

    assert isinstance(buffer, Buffer)
    assert buffer.sensor_id == sensor.sensor_id
    assert buffer.id == sensor.sensor_id
    assert buffer.readings == [sensor]
    assert sensor.sensor_id in manager.buffers
    assert buffer.last_update is not None


def test_create_duplicate_buffer(manager, sensor):
    first = manager.create(sensor)
    second = manager.create(sensor)

    assert second is None
    assert manager.buffers[sensor.sensor_id] is first
    assert len(manager.buffers) == 1


def test_add_creates_buffer(manager, sensor):
    ack = manager.add(sensor)

    assert ack.ok
    assert ack.status == Status.SUCCESS
    assert sensor.sensor_id in manager.buffers
    assert manager.buffers[sensor.sensor_id].readings == [sensor]


def test_add_existing_buffer(manager, sensor):
    manager.create(sensor)

    with patch.object(
        Buffer,
        "add_reading",
        return_value=None,
        autospec=True,
    ) as mock_add:
        ack = manager.add(sensor)

    assert ack.ok
    mock_add.assert_called_once_with(
        manager.buffers[sensor.sensor_id],
        sensor,
    )
    assert manager.flush_queue.empty()


def test_add_flushes_to_queue(manager, sensor):
    manager.create(sensor)

    flushed = Buffer(
        id="flushed-1",
        sensor_id=sensor.sensor_id,
        readings=[sensor, sensor],
        last_update=datetime.now(UTC),
    )

    with patch.object(
        Buffer,
        "add_reading",
        return_value=flushed,
        autospec=True,
    ):
        ack = manager.add(sensor)

    assert ack.ok
    assert manager.flush_queue.get_nowait() is flushed


def test_add_restores_when_queue_full(sensor):
    flush_queue = queue.Queue(maxsize=1)
    flush_queue.put("occupied")

    manager = BufferManager(flush_queue)
    manager.create(sensor)

    buffer = manager.buffers[sensor.sensor_id]

    # Real flush and real restore.
    buffer.window_size = 1
    buffer.flush_size = 1

    ack = manager.add(sensor.model_copy(update={"value": 30.0}))

    assert ack.ok
    assert flush_queue.qsize() == 1
    assert [s.value for s in buffer.readings] == [
        sensor.value,
        30.0,
    ]


def test_add_handles_flush_exception(manager, sensor):
    manager.create(sensor)

    with patch.object(
        Buffer,
        "add_reading",
        side_effect=RuntimeError("Flush failed"),
        autospec=True,
    ):
        ack = manager.add(sensor)

    assert ack.ok
    assert ack.status == Status.SUCCESS


def test_get_existing_buffer(manager, sensor):
    created = manager.create(sensor)

    result = manager.get(sensor.sensor_id)

    assert result is created
    assert isinstance(result, Buffer)


def test_get_missing_buffer(manager):
    result = manager.get("unknown")

    assert isinstance(result, Ack)
    assert result.status == Status.FAILED


def test_delete_existing_buffer(manager, sensor):
    manager.create(sensor)

    ack = manager.delete(sensor.sensor_id)

    assert ack.ok
    assert ack.status == Status.SUCCESS
    assert sensor.sensor_id not in manager.buffers


def test_delete_missing_buffer(manager):
    ack = manager.delete("unknown")

    assert not ack.ok
    assert ack.status == Status.FAILED


def test_added_ack(manager, sensor):
    ack = manager._added(sensor)

    assert ack.ok
    assert ack.status == Status.SUCCESS
    assert ack.sender == Component.BUFFER
    assert ack.receiver == Component.CLUSTER
    assert ack.detail == "Sensor sensor-1 added successfully"


def test_flush_is_logged(manager, sensor):
    manager.create(sensor)
    buffer = manager.buffers[sensor.sensor_id]

    # Trigger a real flush.
    buffer.window_size = 1
    buffer.flush_size = 1

    with patch("guardian_layer.managers.buffer_manger.logger") as mock_logger:
        ack = manager.add(sensor.model_copy(update={"value": 30.0}))

    assert ack.ok
    mock_logger.info.assert_called_once()

    args, kwargs = mock_logger.info.call_args

    assert args[0] == "Buffer flushed"
    assert kwargs["buffer_id"] == buffer.id
    assert kwargs["sensor_id"] == sensor.sensor_id
    assert kwargs["flushed"] == 1
    assert kwargs["flushed_buffer_id"]
    assert kwargs["duration_us"] >= 0


def test_lock_not_held_during_worker_consumption(
    manager,
    sensor,
):
    # Configure a small sliding window.
    manager.create(sensor)
    source_buffer = manager.buffers[sensor.sensor_id]
    source_buffer.window_size = 3
    source_buffer.flush_size = 2

    # Fill the buffer.
    for i in range(2):
        reading = sensor.model_copy(update={"value": float(i)})
        manager.add(reading)

    # Trigger a flush.
    new_reading = sensor.model_copy(update={"value": 3.0})
    manager.add(new_reading)

    # Simulate a worker retrieving the flushed buffer.
    flushed_buffer = manager.flush_queue.get_nowait()

    assert isinstance(flushed_buffer, Buffer)
    assert flushed_buffer.length == 2

    # Worker begins consuming the flushed data.
    processing_started = threading.Event()
    allow_processing_to_finish = threading.Event()

    def worker():
        processing_started.set()

        # Simulate processing the flushed readings.
        assert allow_processing_to_finish.wait(timeout=5)
        assert flushed_buffer.length == 2

    worker_thread = threading.Thread(target=worker)
    worker_thread.start()

    try:
        assert processing_started.wait(timeout=5)

        # The source buffer must remain unlocked
        # while the worker is processing flushed data.
        acquired = source_buffer._lock.acquire(timeout=1)

        assert acquired, "Source buffer lock is held during worker processing"

        if acquired:
            source_buffer._lock.release()

    finally:
        allow_processing_to_finish.set()
        worker_thread.join(timeout=5)
        manager.flush_queue.task_done()

    assert not worker_thread.is_alive()


def test_each_flush_is_logged(sensor):
    manager = BufferManager()

    # Create buffer with one initial reading.
    manager.create(sensor)

    buffer = manager.buffers[sensor.sensor_id]
    buffer.window_size = 4
    buffer.flush_size = 2

    # First flush: readings 1,2,3,4 -> add 5
    # Second flush: readings 3,4,5,6 -> add 7
    with patch("guardian_layer.managers.buffer_manger.logger") as mock_logger:
        for i in range(1, 8):
            reading = sensor.model_copy(update={"value": float(i)})
            manager.add(reading)

    # Two successful flushes must produce two logs.
    flush_logs = [
        call
        for call in mock_logger.info.call_args_list
        if call.args and call.args[0] == "Buffer flushed"
    ]

    assert len(flush_logs) == 2

    for log_call in flush_logs:
        assert log_call.kwargs["buffer_id"] == buffer.id
        assert log_call.kwargs["sensor_id"] == sensor.sensor_id
        assert log_call.kwargs["flushed"] == 2
        assert log_call.kwargs["duration_us"] >= 0

        assert log_call.kwargs["flushed_buffer_id"]

    # Confirm two flushed buffers entered the queue.
    assert manager.flush_queue.qsize() == 2


def test_no_flush_no_log(sensor):
    manager = BufferManager()
    manager.create(sensor)

    buffer = manager.buffers[sensor.sensor_id]
    buffer.window_size = 10
    buffer.flush_size = 2

    with patch("guardian_layer.managers.buffer_manger.logger") as mock_logger:
        manager.add(sensor.model_copy(update={"value": 2.0}))

    flush_logs = [
        call
        for call in mock_logger.info.call_args_list
        if call.args and call.args[0] == "Buffer flushed"
    ]

    assert len(flush_logs) == 0
    assert manager.flush_queue.empty()


def test_failed_enqueue_is_logged(sensor):
    flush_queue = queue.Queue(maxsize=1)
    flush_queue.put("occupied")

    manager = BufferManager(flush_queue)
    manager.create(sensor)

    buffer = manager.buffers[sensor.sensor_id]
    buffer.window_size = 1
    buffer.flush_size = 1

    with patch("guardian_layer.managers.buffer_manger.logger") as mock_logger:
        ack = manager.add(sensor.model_copy(update={"value": 2.0}))

    assert ack.ok
    mock_logger.error.assert_called_once()

    args, kwargs = mock_logger.error.call_args

    assert args[0] == "Flush queue full, readings restored"
    assert kwargs["buffer_id"] == buffer.id
    assert kwargs["sensor_id"] == sensor.sensor_id
    assert kwargs["restored"] == 1

    assert [s.value for s in buffer.readings] == [
        sensor.value,
        2.0,
    ]
