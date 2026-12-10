"""One check per fault kind: does the fault show inside this window (#186)?

A check compares the window with and without its fault. An offset that only moves the
whole window is not a visible drift: the models' features ignore the level.
"""

from collections.abc import Callable

import numpy as np

from guardian_layer.utils.dataset_config import VisibilitySettings
from guardian_layer.utils.schema import FloatArray, VisibilityContext

VisibilityCheck = Callable[[VisibilityContext], bool]


def stuck_shows(ctx: VisibilityContext) -> bool:
    """Enough readings changed: freezing readings that did not vary changes none."""
    changed = int((ctx.after != ctx.before).sum())
    needed = max(
        ctx.settings.stuck_readings, ctx.settings.stuck_share * len(ctx.before)
    )
    return changed >= needed


def spike_shows(ctx: VisibilityContext) -> bool:
    moved = np.abs(ctx.after - ctx.before).max()
    return bool(moved >= ctx.settings.spike_spreads * ctx.spread)


def drift_shows(ctx: VisibilityContext) -> bool:
    """The added offset rises or falls across the window."""
    rise = np.ptp(ctx.after - ctx.before)
    return bool(rise >= ctx.settings.drift_spreads * ctx.spread)


def noise_shows(ctx: VisibilityContext) -> bool:
    grown = ctx.settings.noise_ratio * ctx.before.std()
    return bool(ctx.after.std() >= grown)


def oscillation_shows(ctx: VisibilityContext) -> bool:
    wave = (ctx.after - ctx.before).std()
    return bool(wave >= ctx.settings.oscillation_spreads * ctx.spread)


def spoof_shows(ctx: VisibilityContext) -> bool:
    moved = abs(ctx.after.mean() - ctx.before.mean())
    return bool(moved >= ctx.settings.spoof_spreads * ctx.spread)


def fabricated_shows(ctx: VisibilityContext) -> bool:
    change = np.sqrt(np.mean((ctx.after - ctx.before) ** 2))
    return bool(change >= ctx.settings.fabricated_spreads * ctx.spread)


VISIBILITY_REGISTRY: dict[str, VisibilityCheck] = {
    "stuck": stuck_shows,
    "spike": spike_shows,
    "drift": drift_shows,
    "noise": noise_shows,
    "oscillation": oscillation_shows,
    "spoof": spoof_shows,
    "sine": fabricated_shows,
    "ramp": fabricated_shows,
    "pattern": fabricated_shows,
    "uniform": fabricated_shows,
}


def is_visible(
    kind: str,
    before: FloatArray,
    after: FloatArray,
    spread: float,
    settings: VisibilitySettings,
) -> bool:
    """Whether the window ``after`` the fault differs from ``before`` the way its kind
    should; a window the fault left as it was never does."""
    if np.array_equal(before, after):
        return False
    return VISIBILITY_REGISTRY[kind](VisibilityContext(before, after, spread, settings))
