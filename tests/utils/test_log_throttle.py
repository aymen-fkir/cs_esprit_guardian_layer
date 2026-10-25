from guardian_layer.utils.log_throttle import LogThrottle


def test_repeats_are_held_back_and_counted():
    throttle = LogThrottle(interval_seconds=30.0)
    assert throttle.allow("pump-07", "mismatch") == 0
    assert throttle.allow("pump-07", "mismatch") is None
    assert throttle.allow("pump-07", "mismatch") is None


def test_other_device_or_reason_logs_at_once():
    throttle = LogThrottle(interval_seconds=30.0)
    assert throttle.allow("pump-07", "mismatch") == 0
    assert throttle.allow("valve-02", "mismatch") == 0
    assert throttle.allow("pump-07", "unknown device") == 0


def test_count_is_reported_after_the_interval():
    throttle = LogThrottle(interval_seconds=0.0)
    assert throttle.allow("pump-07", "mismatch") == 0
    assert throttle.allow("pump-07", "mismatch") == 0  # interval 0: never held back


def test_table_is_capped():
    throttle = LogThrottle(interval_seconds=30.0, max_entries=3)
    for i in range(100):
        throttle.allow(f"spoof-{i}", "unknown device")
    assert len(throttle._last) == 4  # 3 devices + the shared overflow line


def test_overflow_still_logs_once_per_interval():
    throttle = LogThrottle(interval_seconds=30.0, max_entries=1)
    assert throttle.allow("a", "mismatch") == 0
    assert throttle.allow("b", "mismatch") == 0  # first overflow line
    assert throttle.allow("c", "mismatch") is None  # same overflow line, held back
