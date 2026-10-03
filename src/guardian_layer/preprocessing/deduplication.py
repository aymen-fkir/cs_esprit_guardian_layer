"""Drop repeated messages within one window and count packet-level problems.

Stateless on purpose: consecutive 20 s windows overlap, so a message legitimately
appears in two windows and must not be dropped the second time.
"""

from typing import Any

from guardian_layer.preprocessing.messages import Message, metadata_field

COUNTER_KEYS = (
    "duplicate_count",
    "out_of_order_count",
    "replay_count",
    "packet_gap_max",
)
# packet_order this far behind the highest seen is reordering; further is a replay
OUT_OF_ORDER_TOLERANCE = 2


def dedup_key(message: Message) -> tuple[Any, ...]:
    """(sensor_id, packet_order), or the exact content when there's no packet_order."""
    order = metadata_field(message, "packet_order")
    if order is not None:
        return (message["sensor_id"], order)
    return (message["sensor_id"], message["timestamp"], message["value"])


def deduplicate(
    window: list[Message],
) -> tuple[list[Message], dict[str, dict[str, float]]]:
    """Return the window without repeats, plus packet counters per sensor.

    ``window`` must be in arrival order; the first arrival of each key is kept.
    """
    seen: set[tuple[Any, ...]] = set()
    unique: list[Message] = []
    counters: dict[str, dict[str, float]] = {}
    highest: dict[str, int] = {}  # highest packet_order seen so far, per sensor
    received: dict[str, set[int]] = {}  # in-sequence packet_orders, for gaps

    for message in window:
        sensor_id = message["sensor_id"]
        counts = counters.setdefault(sensor_id, dict.fromkeys(COUNTER_KEYS, 0.0))
        key = dedup_key(message)
        if key in seen:
            counts["duplicate_count"] += 1
            continue
        seen.add(key)

        order = metadata_field(message, "packet_order")
        if order is None:
            unique.append(message)
            continue
        behind = highest.get(sensor_id, order) - order
        if behind > OUT_OF_ORDER_TOLERANCE:
            # counted only: its stale value and old timestamp would corrupt the
            # series, and its packet_order would fake a huge gap
            counts["replay_count"] += 1
            continue
        unique.append(message)
        if behind > 0:
            counts["out_of_order_count"] += 1
        highest[sensor_id] = max(highest.get(sensor_id, order), order)
        received.setdefault(sensor_id, set()).add(order)

    for sensor_id, orders in received.items():
        ordered = sorted(orders)
        gaps = [
            after - before - 1
            for before, after in zip(ordered, ordered[1:], strict=False)
        ]
        counters[sensor_id]["packet_gap_max"] = float(max(gaps, default=0))
    return unique, counters
