"""Inject labelled sensor faults into clean real readings.

Sizes are multiples of each type's normal spread (the median within-window std of
its clean training sensor-windows), so a fault means the same thing for any type.
The random draws keep the research notebook's order: a seeded run gives the same
injected values as the notebook.
"""

import numpy as np

from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import InjectionSettings, get_dataset_settings
from guardian_layer.utils.schema import FloatArray, IntArray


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
    ) -> FloatArray:
        """A faulty copy of one sensor window (needs >= 2 readings)."""
        s = self.settings.faults
        out = values.copy()
        n = len(out)
        sign = rng.choice((-1.0, 1.0))
        if kind == "stuck":  # frozen from a random point to the end
            start = int(rng.integers(0, n - 1))
            out[start:] = out[start]
        elif kind == "spike":  # a few readings jump several spreads
            count = int(rng.integers(1, min(s.spike_count_max, n) + 1))
            picks = rng.choice(n, size=count, replace=False)
            out[picks] += sign * rng.uniform(*s.spike_spreads) * spread
        elif kind == "drift":  # offset growing to its full size at the window end
            out += (
                sign * np.linspace(0.0, 1.0, n) * rng.uniform(*s.drift_spreads) * spread
            )
        elif kind == "noise":  # extra jitter
            out += rng.normal(0.0, rng.uniform(*s.noise_spreads) * spread, n)
        elif kind == "oscillation":  # a sine added on top of the readings
            period = rng.uniform(*s.period_readings)
            phase = rng.uniform(0, 2 * np.pi)
            out += (
                rng.uniform(*s.oscillation_spreads)
                * spread
                * np.sin(2 * np.pi * np.arange(n) / period + phase)
            )
        elif kind == "spoof":  # whole window shifted; neighbours unchanged
            out += sign * rng.uniform(*s.spoof_spreads) * spread
        elif kind == "sine":  # the real readings replaced by a noise-free sine
            period = rng.uniform(*s.period_readings)
            phase = rng.uniform(0, 2 * np.pi)
            out = values.mean() + rng.uniform(*s.sine_spreads) * spread * np.sin(
                2 * np.pi * np.arange(n) / period + phase
            )
        elif kind == "ramp":  # replaced by a perfect straight line
            out = (
                values.mean()
                + sign
                * np.linspace(-0.5, 0.5, n)
                * rng.uniform(*s.ramp_spreads)
                * spread
            )
        elif kind == "pattern":  # replaced by a short motif repeated to the window end
            length = int(rng.integers(s.pattern_values[0], s.pattern_values[1] + 1))
            motif = (
                values.mean()
                + rng.uniform(-s.pattern_spreads, s.pattern_spreads, length) * spread
            )
            out = np.resize(motif, n)
        elif kind == "uniform":  # replaced by random values over the type's whole range
            out = rng.uniform(*value_range, n)
        else:
            raise ValueError(f"unknown fault kind: {kind}")
        # fabricated streams stay in range by definition
        if kind in self.settings.fabricated_kinds:
            out = np.clip(out, *value_range)
        return out

    def inject(
        self,
        values: FloatArray,
        targets: list[IntArray],
        types: list[str],
        spreads: dict[str, float],
        ranges: dict[str, tuple[float, float]],
        rng: np.random.Generator,
        kinds: tuple[str, ...],
    ) -> tuple[FloatArray, list[str]]:
        """Fault a random share of the targets (row indices in time order) in a copy.

        Returns the faulty copy and one kind per target ("" when left untouched,
        including faults that changed nothing).
        """
        faulty = values.copy()
        applied = [""] * len(targets)
        if not kinds:  # nothing to inject: draw nothing
            return faulty, applied
        chosen = rng.choice(
            len(targets),
            size=round(self.settings.inject_share * len(targets)),
            replace=False,
        )
        for index in chosen:
            rows = targets[index]
            kind = str(rng.choice(kinds))
            changed = self.apply_fault(
                faulty[rows], kind, spreads[types[index]], rng, ranges[types[index]]
            )
            if np.array_equal(changed, faulty[rows]):
                continue  # e.g. stuck on a flat window: indistinguishable, stays clean
            faulty[rows] = changed
            applied[index] = kind
        return faulty, applied

    def within_window_spreads(
        self, windows: dict[str, list[FloatArray]]
    ) -> dict[str, float]:
        """Per type, the median std inside one sensor-window, over its windows.

        Faults are sized in multiples of this normal variation, so they stay subtle.
        Windows with too few readings are skipped, and so are flat ones (std 0, e.g.
        light at night), which would drag the median to 0.
        """
        min_samples = get_settings().preprocess.min_samples
        spreads = {}
        for name, arrays in windows.items():
            stds = np.array([a.std() for a in arrays if len(a) >= min_samples])
            spreads[name] = (
                float(np.median(stds[stds > 0])) if (stds > 0).any() else 0.0
            )
        return spreads
