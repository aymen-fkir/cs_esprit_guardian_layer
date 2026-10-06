from message_factory import make_message

from guardian_layer.preprocessing.deduplication import COUNTER_KEYS, deduplicate


def orders(*packet_orders: int) -> list[dict]:
    """One sensor's messages arriving with these packet_orders, in this order."""
    return [
        make_message(second=i, packet_order=order)
        for i, order in enumerate(packet_orders)
    ]


def test_duplicate_is_dropped_and_counted():
    first = make_message(second=0)
    unique, counters = deduplicate([first, make_message(second=1), dict(first)])
    assert len(unique) == 2
    assert unique[0] is first
    assert counters["water_level-01"]["duplicate_count"] == 1


def test_messages_without_metadata_dedup_on_exact_content():
    repeat = make_message(second=0, with_metadata=False)
    changed = make_message(second=0, value=99.0, with_metadata=False)
    unique, counters = deduplicate([repeat, dict(repeat), changed])
    assert unique == [repeat, changed]
    assert counters["water_level-01"] == {
        "duplicate_count": 1.0,
        "out_of_order_count": 0.0,
        "replay_count": 0.0,
        "packet_gap_max": 0.0,
    }


def test_small_step_back_is_out_of_order():
    _, counters = deduplicate(orders(1, 2, 4, 3))
    assert counters["water_level-01"]["out_of_order_count"] == 1
    assert counters["water_level-01"]["replay_count"] == 0
    assert counters["water_level-01"]["packet_gap_max"] == 0


def test_far_step_back_is_a_replay_and_does_not_fake_a_gap():
    window = orders(10, 11, 12, 3)
    unique, counters = deduplicate(window)
    assert unique == window[:3]  # the replay's stale value stays out of the series
    assert counters["water_level-01"]["replay_count"] == 1
    assert counters["water_level-01"]["out_of_order_count"] == 0
    assert counters["water_level-01"]["packet_gap_max"] == 0


def test_largest_missing_run_is_the_packet_gap():
    _, counters = deduplicate(orders(1, 2, 6, 7, 9))
    assert counters["water_level-01"]["packet_gap_max"] == 3


def test_every_sensor_gets_every_counter():
    window = [make_message("a"), make_message("b", with_metadata=False)]
    _, counters = deduplicate(window)
    assert set(counters) == {"a", "b"}
    for counts in counters.values():
        assert tuple(counts) == COUNTER_KEYS
