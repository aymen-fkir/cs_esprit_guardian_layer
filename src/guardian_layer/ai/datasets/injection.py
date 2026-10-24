"""Inject labelled sensor faults into clean real readings.

Sizes are multiples of each type's normal spread (the median within-window std of
its clean training sensor-windows), so a fault means the same thing for any type.
The random draws keep the research notebook's order: a seeded run gives the same
injected values as the notebook.
"""

from collections import Counter

import numpy as np

from guardian_layer.ai.datasets.fault import FAULT_REGISTRY
from guardian_layer.utils.dataset_config import InjectionSettings, get_dataset_settings
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import FaultContext, FloatArray, IntArray

logger = get_logger(__name__)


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
        sign = rng.choice((-1.0, 1.0))
        handler = FAULT_REGISTRY.get(kind)
        if handler is None:
            raise ValueError(f"unknown fault kind: {kind}")
        out = handler(
            FaultContext(values, rng, self.settings.faults, spread, sign, value_range)
        )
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
        unchanged = 0
        for index in chosen:
            rows = targets[index]
            kind = str(rng.choice(kinds))
            changed = self.apply_fault(
                faulty[rows], kind, spreads[types[index]], rng, ranges[types[index]]
            )
            if np.array_equal(changed, faulty[rows]):
                unchanged += 1
                continue  # e.g. stuck on a flat window: indistinguishable, stays clean
            faulty[rows] = changed
            applied[index] = kind
        kept = Counter(kind for kind in applied if kind)
        logger.info(
            "Injected faults",
            targets=len(targets),
            chosen=len(chosen),
            applied=sum(kept.values()),
            unchanged=unchanged,
            kinds=dict(kept),
        )
        return faulty, applied

    def within_window_spreads(
        self, windows: dict[str, list[FloatArray]], min_samples: int
    ) -> dict[str, float]:
        """Per type, the median std inside one sensor-window, over its windows.

        Faults are sized in multiples of this normal variation, so they stay subtle.
        Windows with too few readings are skipped, and so are flat ones (std 0, e.g.
        light at night), which would drag the median to 0.
        """
        spreads = {}
        for name, arrays in windows.items():
            stds = np.array([a.std() for a in arrays if len(a) >= min_samples])
            spreads[name] = (
                float(np.median(stds[stds > 0])) if (stds > 0).any() else 0.0
            )
        flat = sorted(name for name, spread in spreads.items() if spread == 0.0)
        if flat:
            logger.warning("No usable window to size the faults of types", types=flat)
        return spreads
