from datetime import UTC, datetime

from guardian_layer.preprocessing.messages import timestamp_seconds


def test_naive_timestamp_is_read_as_utc():
    expected = datetime(2026, 10, 2, tzinfo=UTC).timestamp()
    assert timestamp_seconds({"timestamp": "2026-10-02T00:00:00"}) == expected
    assert timestamp_seconds({"timestamp": "2026-10-02T00:00:00Z"}) == expected
