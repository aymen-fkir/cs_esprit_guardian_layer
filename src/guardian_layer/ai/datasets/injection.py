"""Inject labelled sensor faults into clean real readings.

Sizes are multiples of each sensor's normal spread (the median within-window std of
its clean training sensor-windows), so a fault means the same thing for any sensor.
A sensor fault starts at any reading and runs on into the next windows; each window it
touches is labelled only where it shows (``visibility``). Faulted readings move in the
sensor's own steps: arbitrary decimals would give the fault away.
"""

from collections import Counter, defaultdict

import numpy as np

from guardian_layer.ai.datasets.fault import FAULT_REGISTRY
from guardian_layer.ai.datasets.visibility import is_visible
from guardian_layer.utils.dataset_config import InjectionSettings, get_dataset_settings
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import (
    FaultContext,
    FaultTargets,
    FloatArray,
    InjectedFaults,
    IntArray,
)

logger = get_logger(__name__)


def in_steps(values: FloatArray, faulted: FloatArray, step: float) -> FloatArray:
    """``faulted`` with each changed reading a whole number of steps from its value."""
    if step <= 0:
        return faulted
    stepped = values + np.round((faulted - values) / step) * step
    # cuts the float noise of the sum (5.300000000000001), far below the step
    decimals = 9 - int(np.floor(np.log10(step)))
    return np.where(stepped == values, values, np.round(stepped, decimals))


def window_spread(values: FloatArray) -> float:
    """The std of a window's readings; 0 when all are one value, whose std can round
    to 1e-15."""
    return float(values.std()) if np.ptp(values) > 0 else 0.0


class FaultInjector:
    def __init__(self, settings: InjectionSettings | None = None):
        self.settings = settings or get_dataset_settings().injection

    def apply_fault(
        self,
        values: FloatArray,
        kind: str,
        spread: float,
        rng: np.random.Generator,
        value_range: tuple[float, float],
        elapsed: FloatArray,
        step: float = 0.0,
    ) -> FloatArray:
        """A faulty copy of one fault's readings, ``elapsed`` windows into it."""
        sign = rng.choice((-1.0, 1.0))
        handler = FAULT_REGISTRY.get(kind)
        if handler is None:
            raise ValueError(f"unknown fault kind: {kind}")
        context = FaultContext(
            values, rng, self.settings.faults, spread, sign, value_range, elapsed
        )
        out = in_steps(values, handler(context), step)
        # fabricated streams stay in range by definition
        if kind in self.settings.fabricated_kinds:
            out = np.clip(out, *value_range)
        return out

    def inject(
        self,
        values: FloatArray,
        targets: FaultTargets,
        rng: np.random.Generator,
        kinds: tuple[str, ...],
    ) -> InjectedFaults:
        """Fault a share of the targets in a copy of ``values``, each kind the same
        number of training targets, and of test ones."""
        count = len(targets.rows)
        faults = InjectedFaults(
            values.copy(), [""] * count, np.zeros(count, dtype=np.bool_)
        )
        if not kinds:  # nothing to inject: draw nothing
            return faults
        wanted = 0
        missing: Counter[str] = Counter()
        seconds: defaultdict[str, list[float]] = defaultdict(list)
        for side in (targets.train, ~targets.train):
            own = np.flatnonzero(side)
            for kind, share in zip(
                kinds, self.kind_shares(len(own), len(kinds), rng), strict=True
            ):
                wanted += share
                missing[kind] += share - self.inject_kind(
                    faults, targets, rng.permutation(own), kind, share, rng, seconds
                )
        per_kind = Counter(kind for kind in faults.kinds if kind)
        logger.info(
            "Injected faults",
            source=targets.source,
            targets=count,
            wanted=wanted,
            faulted=per_kind.total(),
            excluded=int(faults.excluded.sum()),
            per_kind=dict(per_kind),
            # shortest, median, longest fault
            fault_seconds={
                kind: [min(lengths), float(np.median(lengths)), max(lengths)]
                for kind, lengths in seconds.items()
            },
        )
        if +missing:
            logger.warning(
                "Faults below their share",
                source=targets.source,
                missing=dict(+missing),
            )
        return faults

    def kind_shares(
        self, targets: int, kinds: int, rng: np.random.Generator
    ) -> list[int]:
        """How many of these targets each kind faults: what is left over after equal
        shares goes to kinds drawn at random."""
        share, left = divmod(round(self.settings.inject_share * targets), kinds)
        shares = np.full(kinds, share)
        shares[rng.permutation(kinds)[:left]] += 1
        return shares.tolist()

    def inject_kind(
        self,
        faults: InjectedFaults,
        targets: FaultTargets,
        candidates: IntArray,
        kind: str,
        share: int,
        rng: np.random.Generator,
        seconds: defaultdict[str, list[float]],
    ) -> int:
        """Add faults of one kind until ``share`` windows show one, and how many do;
        each fault's length goes into ``seconds``."""
        shown = 0
        for first in candidates[: self.settings.tries_per_window * share].tolist():
            if shown == share:
                break
            if faults.kinds[first] or faults.excluded[first]:
                continue  # one fault a window
            windows, onset, stop = self.place(
                faults, targets, first, kind, share - shown, rng
            )
            rows = np.concatenate([targets.rows[window] for window in windows])
            fault = rows[onset:stop]
            time = targets.seconds[fault] - targets.seconds[fault[0]]
            before = faults.values[rows]
            after = before.copy()
            after[onset:stop] = self.apply_fault(
                before[onset:stop],
                kind,
                float(targets.spread[first]),
                rng,
                targets.ranges[first],
                time / targets.window_seconds,
                float(targets.step[first]),
            )
            found = self.mark(faults, targets, windows, kind, before, after)
            if found:
                seconds[kind].append(float(time[-1]))
                shown += found
        return shown

    def place(
        self,
        faults: InjectedFaults,
        targets: FaultTargets,
        first: int,
        kind: str,
        most: int,
        rng: np.random.Generator,
    ) -> tuple[list[int], int, int]:
        """The windows (at most ``most``) a fault from ``first`` on touches, and which
        of their readings it covers."""
        rows = targets.rows[first]
        if kind not in self.settings.durations:
            return [first], 0, len(rows)
        onset = int(rng.integers(len(rows)))
        shortest, longest = self.settings.durations[kind]
        # drawn on a log scale, or nearly every fault would be a long one
        duration = np.exp(rng.uniform(np.log(shortest), np.log(longest)))
        end = targets.seconds[rows[onset]] + duration
        windows = [first]
        while len(windows) < most:
            after = int(targets.following[windows[-1]])
            if (
                after < 0
                or faults.kinds[after]
                or faults.excluded[after]
                or targets.seconds[targets.rows[after][0]] >= end
            ):
                break
            windows.append(after)
        times = targets.seconds[
            np.concatenate([targets.rows[window] for window in windows])
        ]
        return windows, onset, int(np.searchsorted(times, end))

    def mark(
        self,
        faults: InjectedFaults,
        targets: FaultTargets,
        windows: list[int],
        kind: str,
        before: FloatArray,
        after: FloatArray,
    ) -> int:
        """Label the windows where the fault shows and exclude the others, and how
        many show it; a fault that shows nowhere is not applied."""
        bounds = np.cumsum([len(targets.rows[window]) for window in windows])[:-1]
        shows = [
            is_visible(
                kind,
                clean,
                faulted,
                float(targets.spread[window]),
                self.settings.visibility,
            )
            for window, clean, faulted in zip(
                windows, np.split(before, bounds), np.split(after, bounds), strict=True
            )
        ]
        if not any(shows):
            return 0
        for window, faulted, shown in zip(
            windows, np.split(after, bounds), shows, strict=True
        ):
            faults.values[targets.rows[window]] = faulted
            if shown:
                faults.kinds[window] = kind
            else:
                faults.excluded[window] = True
        return sum(shows)

    def within_window_spreads(
        self, windows: dict[str, list[FloatArray]], min_samples: int
    ) -> dict[str, float]:
        """Per type, the median std inside one sensor-window, over its windows.

        Faults are sized in multiples of this normal variation, so they stay subtle.
        Windows with too few readings are skipped, and so are flat ones (std 0, e.g.
        light at night), which would drag the median to 0.
        """
        spreads = {}
        flat = []
        for name, arrays in windows.items():
            stds = np.array([window_spread(a) for a in arrays if len(a) >= min_samples])
            positive = stds[stds > 0]
            if positive.size:
                spreads[name] = float(np.median(positive))
            else:
                spreads[name] = 0.0
                flat.append(name)
        if flat:
            logger.warning(
                "Types without a spread: their spread-sized faults change nothing",
                types=sorted(flat),
            )
        return spreads
