"""The QARTOD tests that keep real faults out of the clean windows (#186).

Sources without fault labels hold faults of their own: stuck stretches, jumps,
impossible values. A clean window with a reading that fails a test is neither clean nor
faulty. Only research builds a ``CleanScreen``: ``ioos_qc`` is in its group.

``ioos_qc`` rounds times to whole seconds, so it gets reading numbers as times.
"""

import re
from collections import Counter
from collections.abc import Callable
from typing import Any, cast

import ioos_qc.qartod
import numpy as np

from guardian_layer.utils.dataset_config import (
    ScreeningSettings,
    TestLimits,
    get_dataset_settings,
)
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import (
    BoolArray,
    FloatArray,
    IntArray,
    ScreenContext,
    SourceReadings,
    WindowGroups,
)

logger = get_logger(__name__)

# its type hints (Real) refuse floats and arrays
qartod = cast(Any, ioos_qc.qartod)

SUSPECT = int(qartod.QartodFlags.SUSPECT)
FAIL = int(qartod.QartodFlags.FAIL)

# a test's flag of each reading of one sensor, from its limits
ScreenTest = Callable[[ScreenContext, tuple[float, float]], IntArray]


def gross_range(ctx: ScreenContext, limits: tuple[float, float]) -> IntArray:
    return as_flags(qartod.gross_range_test(ctx.values, fail_span=limits))


def spike(ctx: ScreenContext, limits: tuple[float, float]) -> IntArray:
    """A jump there and back: a real event does not return in one reading."""
    if not ctx.spread:
        return np.zeros(len(ctx.values), dtype=np.int64)
    gapped, at = with_gaps(ctx)
    suspect, fail = (limit * ctx.spread for limit in limits)
    flags = qartod.spike_test(gapped, suspect, fail, method="differential")
    return as_flags(flags)[at]


def rate_of_change(ctx: ScreenContext, limits: tuple[float, float]) -> IntArray:
    if not ctx.spread:
        return np.zeros(len(ctx.values), dtype=np.int64)
    gapped, at = with_gaps(ctx)
    suspect, fail = (limit * ctx.spread for limit in limits)
    flags = qartod.rate_of_change_test(gapped, np.arange(len(gapped)), suspect, fail)
    return as_flags(flags)[at]


def flat_line(ctx: ScreenContext, limits: tuple[float, float]) -> IntArray:
    """A stretch at one value takes its worst flag from its first reading on: ioos_qc
    flags only the readings past the time limit."""
    suspect, fail = (int(round(hours * 3600 / ctx.period)) for hours in limits)
    flags = np.zeros(len(ctx.values), dtype=np.int64)
    moved = np.flatnonzero(ctx.starts | (np.diff(ctx.values, prepend=np.nan) != 0))
    ends = np.append(moved[1:], len(ctx.values))
    for start, end in zip(moved, ends, strict=True):
        if end - start <= suspect:
            continue
        # no more readings than the test needs: it copies each one's whole time limit
        stretch = ctx.values[start : min(end, start + fail + 2)]
        # the values are equal, so any tolerance does; at 0 it never flags
        worst = qartod.flat_line_test(
            stretch, np.arange(len(stretch)), suspect, fail, tolerance=1e-9
        )
        flags[start:end] = as_flags(worst).max()
    return flags


SCREEN_REGISTRY: dict[str, ScreenTest] = {
    "gross_range": gross_range,
    "spike": spike,
    "rate_of_change": rate_of_change,
    "flat_line": flat_line,
}


def as_flags(flags: np.ndarray) -> IntArray:
    """SUSPECT, FAIL, or 0: the other flags (good, untested, missing) say nothing."""
    plain = np.asarray(np.ma.getdata(flags)).astype(np.int64)
    return np.where(np.isin(plain, (SUSPECT, FAIL)), plain, 0)


def with_gaps(ctx: ScreenContext) -> tuple[FloatArray, IntArray]:
    """The values with a NaN, which no test reads, before each reading that follows
    missing ones; and where each reading went."""
    before = np.flatnonzero(ctx.starts)
    gapped = np.insert(ctx.values, before, np.nan)
    return gapped, np.arange(len(ctx.values)) + np.cumsum(ctx.starts)


def limits_of(limits: TestLimits, name: str) -> tuple[float, float] | None:
    """The limits of the first pattern found in ``name``; None: no test."""
    return next(
        (span for pattern, span in limits.items() if re.search(pattern, name)), None
    )


class CleanScreen:
    def __init__(self, settings: ScreeningSettings | None = None):
        self.settings = settings or get_dataset_settings().screening

    def __call__(
        self, data: SourceReadings, groups: WindowGroups, spreads: FloatArray
    ) -> BoolArray:
        """Which clean sensor-windows hold a reading that fails a test."""
        source = str(data.info.source)
        dirty = np.zeros(len(groups.groups), dtype=np.bool_)
        if source in self.settings.labelled_sources:
            return dirty
        failed: dict[str, Counter[str]] = {}
        for test, flags in self.window_flags(data, groups, spreads).items():
            fails = groups.clean & (flags == FAIL)
            dirty |= fails
            for name in groups.group_type[fails].tolist():
                failed.setdefault(name, Counter())[test] += 1
        logger.info(
            "Screened clean windows",
            source=source,
            clean=int(groups.clean.sum()),
            excluded=int(dirty.sum()),
            # per type, the windows each test excluded; one can fail several
            failed={name: dict(counts) for name, counts in failed.items()},
        )
        return dirty

    def window_flags(
        self, data: SourceReadings, groups: WindowGroups, spreads: FloatArray
    ) -> dict[str, IntArray]:
        """Per test, the worst flag of each sensor-window's readings: SUSPECT, FAIL or
        0."""
        readings = data.readings
        flags = {
            test: np.zeros(len(readings.value), dtype=np.int64)
            for test in SCREEN_REGISTRY
        }
        order = np.lexsort((readings.slot, readings.sensor))
        sensors = readings.sensor[order]
        breaks = np.flatnonzero(np.diff(sensors)) + 1
        for rows in np.split(order, breaks):
            sensor = int(readings.sensor[rows[0]])
            name = f"{data.info.source}/{data.sensors.sensor_type[sensor]}"
            gaps = np.diff(readings.slot[rows]) > self.settings.gap_slots
            ctx = ScreenContext(
                values=readings.value[rows],
                starts=np.append(True, gaps),
                spread=float(spreads[sensor]),
                period=float(data.info.sample_seconds),
            )
            for test, run in SCREEN_REGISTRY.items():
                limits = limits_of(getattr(self.settings, test), name)
                if limits is not None:
                    flags[test][rows] = run(ctx, limits)
        rows = np.concatenate(groups.groups)
        starts = np.cumsum([0, *(len(group) for group in groups.groups[:-1])])
        return {
            test: np.maximum.reduceat(of_reading[rows], starts)
            for test, of_reading in flags.items()
        }
