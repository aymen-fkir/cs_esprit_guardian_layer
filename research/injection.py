"""Inject labelled sensor faults (label 1) into clean real readings.

Sizes are multiples of each type's normal spread (std of its normal training values),
so a fault means the same thing for temperature, humidity and light.
"""

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

FAULT_KINDS = ("stuck", "spike", "drift", "noise", "oscillation", "spoof")
INJECT_SHARE = 0.10  # share of eligible sensor-windows that get a fault


def apply_fault(
    values: FloatArray, kind: str, spread: float, rng: np.random.Generator
) -> FloatArray:
    """A faulty copy of one sensor's readings in one window (needs >= 2 readings)."""
    out = values.copy()
    n = len(out)
    sign = rng.choice((-1.0, 1.0))
    if kind == "stuck":  # frozen from a random point to the end
        start = int(rng.integers(0, n - 1))
        out[start:] = out[start]
    elif kind == "spike":  # 1-3 readings jump 5-10 spreads
        count = int(rng.integers(1, min(3, n) + 1))
        picks = rng.choice(n, size=count, replace=False)
        out[picks] += sign * rng.uniform(5, 10) * spread
    elif kind == "drift":  # offset growing to 3-6 spreads at the window end
        out += sign * np.linspace(0.0, 1.0, n) * rng.uniform(3, 6) * spread
    elif kind == "noise":  # extra jitter of 1-3 spreads
        out += rng.normal(0.0, rng.uniform(1, 3) * spread, n)
    elif kind == "oscillation":  # sine of 2-4 spreads, period 4-8 readings
        period = rng.uniform(4, 8)
        phase = rng.uniform(0, 2 * np.pi)
        out += (
            rng.uniform(2, 4)
            * spread
            * np.sin(2 * np.pi * np.arange(n) / period + phase)
        )
    elif kind == "spoof":  # whole window shifted 3-6 spreads; neighbours unchanged
        out += sign * rng.uniform(3, 6) * spread
    else:
        raise ValueError(f"unknown fault kind: {kind}")
    return out


def inject(
    values: dict[str, FloatArray],
    targets: list[tuple[str, IntArray]],
    spreads: dict[str, float],
    rng: np.random.Generator,
) -> tuple[dict[str, FloatArray], list[str]]:
    """Fault a random INJECT_SHARE of the targets (type, rows) in a copy of ``values``.

    Returns the faulty copy and one kind per target ("" when left untouched, including
    faults that changed nothing).
    """
    faulty = {name: column.copy() for name, column in values.items()}
    kinds = [""] * len(targets)
    chosen = rng.choice(
        len(targets), size=round(INJECT_SHARE * len(targets)), replace=False
    )
    for index in chosen:
        name, rows = targets[index]
        kind = str(rng.choice(FAULT_KINDS))
        changed = apply_fault(faulty[name][rows], kind, spreads[name], rng)
        if np.array_equal(changed, faulty[name][rows]):
            continue  # e.g. stuck on a flat window: indistinguishable, stays label 0
        faulty[name][rows] = changed
        kinds[index] = kind
    return faulty, kinds
