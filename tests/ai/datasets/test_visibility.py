import numpy as np
import pytest

from guardian_layer.ai.datasets.fault import FAULT_REGISTRY
from guardian_layer.ai.datasets.visibility import VISIBILITY_REGISTRY, is_visible
from guardian_layer.utils.dataset_config import VisibilitySettings

SETTINGS = VisibilitySettings()
BEFORE = np.random.default_rng(0).normal(size=20)  # about one spread of jitter
SPREAD = 1.0


def changed(rows, value):
    after = BEFORE.copy()
    after[rows] = value
    return after


ROOM = np.linspace(0.0, 1.0, 20)
WAVE = np.sin(np.arange(20) * 2 * np.pi / 5)
FLAT = BEFORE.mean()
# kind -> (a window where the fault shows, one where it does not)
CASES = {
    "stuck": (changed(slice(8, None), BEFORE[8]), changed(slice(17, None), BEFORE[17])),
    "spike": (BEFORE + 7.0 * (ROOM == 0), BEFORE + 1.0 * (ROOM == 0)),
    # a drift that began windows ago only adds an offset here: nothing rises
    "drift": (BEFORE + 4.0 * ROOM, BEFORE + 4.0),
    "noise": (BEFORE * 2.5, BEFORE * 1.1),
    "oscillation": (BEFORE + 3.0 * WAVE, BEFORE + 0.2 * WAVE),
    "spoof": (BEFORE + 4.0, BEFORE + 0.5),
    "sine": (FLAT + 3.0 * WAVE, BEFORE + 0.1),
    "ramp": (FLAT + 4.0 * (ROOM - 0.5), BEFORE + 0.1),
    "pattern": (np.resize([2.0, -2.0], 20), BEFORE + 0.1),
    "uniform": (np.linspace(-50.0, 50.0, 20), BEFORE + 0.1),
}


def test_every_fault_kind_has_a_check():
    assert VISIBILITY_REGISTRY.keys() == FAULT_REGISTRY.keys() == CASES.keys()


@pytest.mark.parametrize("kind", CASES)
def test_a_clear_fault_is_visible(kind):
    assert is_visible(kind, BEFORE, CASES[kind][0], SPREAD, SETTINGS)


@pytest.mark.parametrize("kind", CASES)
def test_a_faint_fault_is_not(kind):
    assert not is_visible(kind, BEFORE, CASES[kind][1], SPREAD, SETTINGS)


@pytest.mark.parametrize("kind", CASES)
def test_an_unchanged_window_is_never_visible(kind):
    assert not is_visible(kind, BEFORE, BEFORE.copy(), SPREAD, SETTINGS)
    flat = np.full(20, 3.0)
    assert not is_visible(kind, flat, flat.copy(), 0.0, SETTINGS)


def test_a_stuck_window_that_was_already_flat_is_not_visible():
    before = np.concatenate([np.zeros(18), [1.0, 0.0]])
    assert not is_visible("stuck", before, np.zeros(20), SPREAD, SETTINGS)


def test_a_falling_drift_is_visible():
    assert is_visible("drift", BEFORE, BEFORE - 4.0 * ROOM, SPREAD, SETTINGS)


def test_thresholds_come_from_the_settings():
    strict = VisibilitySettings(spike_spreads=8.0)
    assert not is_visible("spike", BEFORE, CASES["spike"][0], SPREAD, strict)
