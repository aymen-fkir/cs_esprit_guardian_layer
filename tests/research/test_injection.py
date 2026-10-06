import sys
from pathlib import Path

import numpy as np
import pytest

# research/ isn't an installed package; put the repo root on sys.path to import it
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from research.injection import (  # noqa: E402
    FAULT_KINDS,
    INJECT_SHARE,
    apply_fault,
    inject,
)

CLEAN = np.linspace(20.0, 21.0, 20)


def faulty(kind, seed=0):
    return apply_fault(CLEAN, kind, spread=1.0, rng=np.random.default_rng(seed))


def test_stuck_freezes_the_end_of_the_window():
    out = faulty("stuck")
    assert out[-1] == out[-2]
    assert not np.array_equal(out, CLEAN)


def test_spike_moves_one_to_three_readings_far():
    moved = np.abs(faulty("spike") - CLEAN)
    assert 1 <= (moved > 0).sum() <= 3
    assert moved.max() >= 5


def test_drift_grows_towards_the_window_end():
    offset = np.abs(faulty("drift") - CLEAN)
    assert offset[0] == pytest.approx(0.0)
    assert offset[-1] >= 3
    assert np.all(np.diff(offset) >= -1e-12)


def test_noise_and_oscillation_add_variation():
    for kind in ("noise", "oscillation"):
        assert np.std(faulty(kind) - CLEAN) > 0.5


def test_spoof_shifts_the_whole_window():
    offset = faulty("spoof") - CLEAN
    assert np.allclose(offset, offset[0])
    assert abs(offset[0]) >= 3


def test_unknown_kind_is_rejected():
    with pytest.raises(ValueError):
        faulty("gremlins")


def test_inject_labels_the_faulted_share_and_leaves_the_rest():
    values = {"temperature": np.tile(CLEAN, 50)}
    targets = [("temperature", np.arange(i * 20, i * 20 + 20)) for i in range(50)]
    out, kinds = inject(values, targets, {"temperature": 1.0}, np.random.default_rng(1))
    assert sum(1 for kind in kinds if kind) == round(INJECT_SHARE * 50)
    assert set(kinds) <= {"", *FAULT_KINDS}
    for (_, rows), kind in zip(targets, kinds, strict=True):
        changed = not np.array_equal(out["temperature"][rows], CLEAN)
        assert changed == bool(kind)
    assert np.array_equal(values["temperature"], np.tile(CLEAN, 50))  # input untouched


def test_inject_is_reproducible_with_the_same_seed():
    values = {"temperature": np.tile(CLEAN, 10)}
    targets = [("temperature", np.arange(i * 20, i * 20 + 20)) for i in range(10)]
    first = inject(values, targets, {"temperature": 1.0}, np.random.default_rng(3))
    again = inject(values, targets, {"temperature": 1.0}, np.random.default_rng(3))
    assert first[1] == again[1]
    assert np.array_equal(first[0]["temperature"], again[0]["temperature"])


def test_a_fault_that_changes_nothing_is_not_labelled():
    constant = np.full(20, 21.0)  # stuck on a constant window is a no-op
    values = {"light": np.tile(constant, 200)}
    targets = [("light", np.arange(i * 20, i * 20 + 20)) for i in range(200)]
    out, kinds = inject(values, targets, {"light": 1.0}, np.random.default_rng(4))
    assert "stuck" not in kinds
    for (_, rows), kind in zip(targets, kinds, strict=True):
        assert (not np.array_equal(out["light"][rows], constant)) == bool(kind)
