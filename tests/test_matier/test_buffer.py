from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from unittest.mock import patch

import pytest

from guardian_layer.utils.schema import Buffer, Metadata, Sensor


@pytest.fixture
def make_sensor():
    def _make_sensor(value: int = 0) -> Sensor:
        return Sensor(
            sensor_id="sensor-1",
            cluster_id="temperature",
            value=float(value),
            unit="C",
            timestamp=datetime.now(UTC),
            metadata=Metadata(
                lat=36.8,
                lon=10.18,
                packet_order=value,
                type="temperature",
                lower_range=-20,
                upper_range=10000,
            ),
        )

    return _make_sensor


@pytest.fixture
def make_buffer(make_sensor):
    def _make_buffer(
        values=None,
        window_size=5,
        flush_size=2,
    ) -> Buffer:
        values = [] if values is None else values

        return Buffer(
            id="buffer-1",
            sensor_id="sensor-1",
            readings=[make_sensor(v) for v in values],
            last_update=datetime.now(UTC),
            window_size=window_size,
            flush_size=flush_size,
        )

    return _make_buffer


def values_of(readings):
    return [int(sensor.value) for sensor in readings]


# --------------------------------------------------
# 1. Initialization
# --------------------------------------------------


def test_buffer_initialization(make_buffer):
    buffer = make_buffer([1, 2, 3])

    assert buffer.id == "buffer-1"
    assert buffer.sensor_id == "sensor-1"
    assert buffer.length == 3
    assert buffer.window_size == 5
    assert buffer.flush_size == 2
    assert values_of(buffer.readings) == [1, 2, 3]


def test_buffer_default_configuration(make_sensor):
    buffer = Buffer(
        id="buffer-1",
        sensor_id="sensor-1",
        readings=[make_sensor(1)],
        last_update=datetime.now(UTC),
    )

    assert buffer.window_size == 200
    assert buffer.flush_size == 100
    assert buffer.length == 1


# --------------------------------------------------
# 2. Adding readings
# --------------------------------------------------


def test_add_reading_without_flush(make_buffer, make_sensor):
    buffer = make_buffer([1, 2])

    result = buffer.add_reading(make_sensor(3))

    assert result is None
    assert values_of(buffer.readings) == [1, 2, 3]
    assert buffer.length == 3


def test_no_flush_before_window_full(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3])

    result = buffer.add_reading(make_sensor(4))

    assert result is None
    assert buffer.length == 4
    assert values_of(buffer.readings) == [1, 2, 3, 4]


# --------------------------------------------------
# 3. Sliding window flushing
# --------------------------------------------------


def test_flush_when_window_size_reached(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3, 4, 5])

    flushed = buffer.add_reading(make_sensor(6))

    assert flushed is not None
    assert isinstance(flushed, Buffer)
    assert flushed.length == 2
    assert values_of(flushed.readings) == [1, 2]


def test_new_reading_appended_after_flush(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3, 4, 5])

    flushed = buffer.add_reading(make_sensor(6))

    assert flushed is not None
    assert values_of(buffer.readings) == [3, 4, 5, 6]
    assert buffer.length == 4


def test_flush_returns_oldest_readings_in_order(make_buffer, make_sensor):
    buffer = make_buffer(
        [10, 20, 30, 40, 50],
        flush_size=3,
    )

    flushed = buffer.add_reading(make_sensor(60))

    assert flushed is not None
    assert values_of(flushed.readings) == [10, 20, 30]


def test_flushed_readings_removed_from_source(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3, 4, 5])

    flushed = buffer.add_reading(make_sensor(6))

    assert flushed is not None

    flushed_values = values_of(flushed.readings)
    remaining_values = values_of(buffer.readings)

    assert flushed_values == [1, 2]
    assert remaining_values == [3, 4, 5, 6]
    assert set(flushed_values).isdisjoint(remaining_values)


def test_multiple_flushes_preserve_all_readings(make_buffer, make_sensor):
    buffer = make_buffer(
        window_size=5,
        flush_size=2,
    )

    all_flushed = []

    for i in range(15):
        flushed = buffer.add_reading(make_sensor(i))

        if flushed is not None:
            all_flushed.extend(flushed.readings)

    all_readings = all_flushed + buffer.readings

    assert values_of(all_readings) == list(range(15))
    assert len(all_readings) == 15
    assert buffer.length <= buffer.window_size


def test_flushed_buffer_has_correct_metadata(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3, 4, 5])

    flushed = buffer.add_reading(make_sensor(6))

    assert flushed is not None
    assert flushed.id != buffer.id
    assert flushed.sensor_id == buffer.sensor_id
    assert flushed.window_size == buffer.window_size
    assert flushed.flush_size == buffer.flush_size
    assert flushed.last_update == flushed.last_flush


# --------------------------------------------------
# 4. Timestamps
# --------------------------------------------------


def test_last_update_changes_on_add(make_buffer, make_sensor):
    buffer = make_buffer([1])

    before = datetime.now(UTC)

    buffer.add_reading(make_sensor(2))

    after = datetime.now(UTC)

    assert before <= buffer.last_update <= after


def test_last_flush_updates_when_flushing(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3, 4, 5])

    before = datetime.now(UTC)

    flushed = buffer.add_reading(make_sensor(6))

    after = datetime.now(UTC)

    assert flushed is not None
    assert before <= buffer.last_flush <= after
    assert flushed.last_flush == buffer.last_flush


def test_last_flush_unchanged_without_flush(make_buffer, make_sensor):
    buffer = make_buffer([1])

    old_last_flush = buffer.last_flush

    result = buffer.add_reading(make_sensor(2))

    assert result is None
    assert buffer.last_flush == old_last_flush


def test_last_update_changes_after_flush(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3, 4, 5])

    before = datetime.now(UTC)

    buffer.add_reading(make_sensor(6))

    after = datetime.now(UTC)

    assert before <= buffer.last_update <= after


# --------------------------------------------------
# 5. Restore
# --------------------------------------------------


def test_restore_readings_at_front(make_buffer, make_sensor):
    buffer = make_buffer([3, 4, 5])

    buffer.restore(
        [
            make_sensor(1),
            make_sensor(2),
        ]
    )

    assert values_of(buffer.readings) == [1, 2, 3, 4, 5]


def test_restore_preserves_reading_order(make_buffer, make_sensor):
    buffer = make_buffer([4, 5])

    buffer.restore(
        [
            make_sensor(1),
            make_sensor(2),
            make_sensor(3),
        ]
    )

    assert values_of(buffer.readings) == [1, 2, 3, 4, 5]


def test_failed_flush_preserves_all_readings(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3, 4, 5])

    # The original buffer already exists.
    # Fail only construction of the flushed Buffer.
    with patch(
        "guardian_layer.utils.schema.Buffer",
        side_effect=RuntimeError("Flush construction failed"),
    ):
        with pytest.raises(
            RuntimeError,
            match="Flush construction failed",
        ):
            buffer.add_reading(make_sensor(6))

    # Both the original and new readings must survive.
    assert values_of(buffer.readings) == [1, 2, 3, 4, 5, 6]
    assert buffer.length == 6


# --------------------------------------------------
# 6. Lock behavior
# --------------------------------------------------


def test_lock_released_after_add(make_buffer, make_sensor):
    buffer = make_buffer([1])

    buffer.add_reading(make_sensor(2))

    assert not buffer._lock.locked()


def test_lock_released_after_flush(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3, 4, 5])

    buffer.add_reading(make_sensor(6))

    assert not buffer._lock.locked()


def test_lock_released_after_failed_flush(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3, 4, 5])

    with patch(
        "guardian_layer.utils.schema.Buffer",
        side_effect=RuntimeError("Failure"),
    ):
        with pytest.raises(RuntimeError):
            buffer.add_reading(make_sensor(6))

    assert not buffer._lock.locked()


def test_lock_not_held_while_building_flushed_buffer(make_buffer, make_sensor):
    buffer = make_buffer([1, 2, 3, 4, 5])

    original_buffer_class = Buffer
    checked = []

    def construct_flushed_buffer(*args, **kwargs):
        # Construction must happen outside source lock.
        checked.append(not buffer._lock.locked())
        return original_buffer_class(*args, **kwargs)

    with patch(
        "guardian_layer.utils.schema.Buffer",
        side_effect=construct_flushed_buffer,
    ):
        flushed = buffer.add_reading(make_sensor(6))

    assert flushed is not None
    assert checked == [True]


# --------------------------------------------------
# 7. Concurrency stress test
# --------------------------------------------------


def test_concurrent_writers_no_loss_or_duplicates(make_buffer, make_sensor):
    buffer = make_buffer(
        window_size=20,
        flush_size=10,
    )

    thread_count = 8
    readings_per_thread = 100
    total = thread_count * readings_per_thread

    flushed_batches = []
    result_lock = threading.Lock()
    start_barrier = threading.Barrier(thread_count)

    def writer(thread_id):
        local_flushed = []
        start_barrier.wait()

        for i in range(readings_per_thread):
            value = thread_id * readings_per_thread + i
            sensor = make_sensor(value)

            flushed = buffer.add_reading(sensor)

            if flushed is not None:
                local_flushed.append(flushed)

        with result_lock:
            flushed_batches.extend(local_flushed)

    with ThreadPoolExecutor(max_workers=thread_count) as executor:
        futures = [
            executor.submit(writer, thread_id) for thread_id in range(thread_count)
        ]

        for future in futures:
            future.result(timeout=30)

    all_readings = []

    for flushed in flushed_batches:
        all_readings.extend(flushed.readings)

    all_readings.extend(buffer.readings)

    values = values_of(all_readings)

    assert len(values) == total
    assert len(set(values)) == total
    assert set(values) == set(range(total))
    assert buffer.length <= buffer.window_size


def test_concurrent_writers_respect_window_size(make_buffer, make_sensor):
    buffer = make_buffer(
        window_size=20,
        flush_size=10,
    )

    thread_count = 8
    readings_per_thread = 100

    observed_lengths = []
    result_lock = threading.Lock()

    def writer(thread_id):
        local_lengths = []

        for i in range(readings_per_thread):
            value = thread_id * readings_per_thread + i

            buffer.add_reading(make_sensor(value))

            with buffer._lock:
                local_lengths.append(len(buffer.readings))

        with result_lock:
            observed_lengths.extend(local_lengths)

    with ThreadPoolExecutor(max_workers=thread_count) as executor:
        futures = [
            executor.submit(writer, thread_id) for thread_id in range(thread_count)
        ]

        for future in futures:
            future.result(timeout=30)

    assert observed_lengths
    assert max(observed_lengths) <= buffer.window_size


# --------------------------------------------------
# 8. Lock hold-time measurements
# --------------------------------------------------


def test_lock_hold_time_measurement(make_buffer, make_sensor, capsys):
    buffer = make_buffer(
        window_size=20,
        flush_size=10,
    )

    class MeasuredLock:
        def __init__(self):
            self.lock = threading.Lock()
            self.hold_times_ns = []
            self.started = None

        def __enter__(self):
            self.lock.acquire()
            self.started = time.perf_counter_ns()
            return self

        def __exit__(self, exc_type, exc_value, traceback):
            started = self.started
            assert started is not None
            duration = time.perf_counter_ns() - started
            self.hold_times_ns.append(duration)
            self.lock.release()

        def locked(self):
            return self.lock.locked()

    measured_lock = MeasuredLock()
    buffer._lock = measured_lock

    for i in range(1000):
        buffer.add_reading(make_sensor(i))

    durations = measured_lock.hold_times_ns

    assert len(durations) == 1000
    assert all(duration >= 0 for duration in durations)
    assert not measured_lock.locked()

    average_us = sum(durations) / len(durations) / 1000
    maximum_us = max(durations) / 1000

    print(f"Average lock hold time: {average_us:.3f} us")
    print(f"Maximum lock hold time: {maximum_us:.3f} us")

    assert average_us >= 0
    assert maximum_us >= average_us
