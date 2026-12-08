"""The object path's per-reading steps on a chunk's arrays (#169): reading times,
first arrivals and PreProcess.deduplicate, with the same results."""

from datetime import datetime, timedelta

import numpy as np
import polars as pl

from guardian_layer.utils.helpers import epoch_seconds
from guardian_layer.utils.schema import BoolArray, FloatArray, IntArray


def reading_times(
    base: datetime, slot_seconds: float, slot: IntArray, whole_seconds: bool = False
) -> FloatArray:
    """Each reading's epoch seconds, made as table_sensors and timestamp_seconds make
    them (a timedelta rounded to microseconds, then .timestamp()), once per slot;
    ``whole_seconds``: cut as whole_second_window cuts them (no microseconds)."""
    distinct, inverse = np.unique(slot, return_inverse=True)
    stamps = (
        base + timedelta(seconds=step * slot_seconds) for step in distinct.tolist()
    )
    seconds = [
        epoch_seconds(stamp.replace(microsecond=0) if whole_seconds else stamp)
        for stamp in stamps
    ]
    return np.array(seconds, dtype=np.float64)[inverse]


def first_arrivals(key_a: IntArray, key_b: IntArray) -> BoolArray:
    """True on the first row of each (key_a, key_b) pair, in row order."""
    frame = pl.DataFrame({"a": key_a, "b": key_b})
    first = frame.select(pl.struct("a", "b").is_first_distinct()).to_series()
    return first.to_numpy()


def late_orders(orders: list[int], tolerance: int) -> tuple[list[bool], int, int]:
    """deduplicate's running-max check on one sensor's orders, in arrival order:
    which it keeps, how many it rejects (replays) and how many arrive late."""
    keep: list[bool] = []
    replays = late = 0
    highest = orders[0]  # deduplicate's highest.get(sensor, order) on the first
    for order in orders:
        behind = highest - order
        if behind > tolerance:
            replays += 1
            keep.append(False)
            continue
        keep.append(True)
        if behind > 0:
            late += 1
        highest = max(highest, order)
    return keep, replays, late


def median_low_orders(sensor: IntArray, order: IntArray, first: BoolArray) -> IntArray:
    """statistics.median_low of each sensor's distinct orders, by sensor index."""
    distinct = np.flatnonzero(first)
    by_sensor = distinct[np.lexsort((order[distinct], sensor[distinct]))]
    sensors, starts, sizes = np.unique(
        sensor[by_sensor], return_index=True, return_counts=True
    )
    median = np.zeros(int(sensor.max()) + 1, dtype=np.int64)
    median[sensors] = order[by_sensor[starts + (sizes - 1) // 2]]
    return median


def gap_max(sensor: IntArray, order: IntArray, kept: BoolArray, size: int) -> IntArray:
    """The largest gap between a sensor's sorted distinct kept orders, by index."""
    rows = np.flatnonzero(kept)
    rows = rows[np.lexsort((order[rows], sensor[rows]))]
    same = sensor[rows][1:] == sensor[rows][:-1]
    gaps = np.zeros(size, dtype=np.int64)
    np.maximum.at(gaps, sensor[rows][1:][same], np.diff(order[rows])[same] - 1)
    return gaps


def deduplicate_orders(
    sensor: IntArray,
    order: IntArray,
    counter_keys: tuple[str, ...],
    max_jump: int,
    out_of_order_tolerance: int,
) -> tuple[BoolArray, dict[int, dict[str, float]]]:
    """PreProcess.deduplicate on readings in arrival order: the kept mask and the
    counters by sensor index.

    Only the running-max check depends on the packets kept before, so only it loops,
    and only for a sensor whose remaining orders step back somewhere: with orders
    that never decrease, nothing is behind and every packet is kept.
    """
    if not len(sensor):
        return np.zeros(0, dtype=np.bool_), {}
    size = int(sensor.max()) + 1
    first = first_arrivals(sensor, order)
    median = median_low_orders(sensor, order, first)
    far = first & (np.abs(order - median[sensor]) > max_jump)
    kept = first & ~far
    replays = np.bincount(sensor[far], minlength=size)
    late = np.zeros(size, dtype=np.int64)
    # each sensor's remaining rows, in arrival order
    rest = np.flatnonzero(kept)
    rest = rest[np.argsort(sensor[rest], kind="stable")]
    back = (sensor[rest][1:] == sensor[rest][:-1]) & (np.diff(order[rest]) < 0)
    for index in np.unique(sensor[rest][1:][back]).tolist():
        rows = rest[sensor[rest] == index]
        keep, rejected, behind = late_orders(
            order[rows].tolist(), out_of_order_tolerance
        )
        kept[rows[~np.array(keep)]] = False
        replays[index] += rejected
        late[index] = behind
    duplicates = np.bincount(sensor[~first], minlength=size)
    gaps = gap_max(sensor, order, kept, size)
    counters: dict[int, dict[str, float]] = {}
    # every sensor of the window, in first-arrival order
    _, firsts = np.unique(sensor, return_index=True)
    for index in sensor[np.sort(firsts)].tolist():
        row = dict.fromkeys(counter_keys, 0.0)
        row["duplicate_count"] = float(duplicates[index])
        row["out_of_order_count"] = float(late[index])
        row["replay_count"] = float(replays[index])
        row["packet_gap_max"] = float(gaps[index])
        counters[index] = row
    return kept, counters
