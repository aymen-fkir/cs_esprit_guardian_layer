import numpy as np
import pytest

from guardian_layer.ai.datasets.injection import FaultInjector
from guardian_layer.utils.dataset_config import InjectionSettings

RANGE = (-100.0, 100.0)


@pytest.fixture
def injector():
    return FaultInjector()


@pytest.fixture
def values():
    return np.arange(10.0)


def fault(injector, values, kind, seed=0, value_range=RANGE):
    return injector.apply_fault(
        values, kind, 1.0, np.random.default_rng(seed), value_range
    )


@pytest.mark.parametrize("seed", range(5))
def test_stuck_freezes_from_one_reading_to_the_end(injector, values, seed):
    out = fault(injector, values, "stuck", seed)
    n = len(values)
    assert any(
        np.array_equal(out[:s], values[:s]) and np.all(out[s:] == values[s])
        for s in range(n - 1)
    )


@pytest.mark.parametrize("seed", range(5))
def test_spike_moves_one_to_three_readings_by_five_to_ten_spreads(
    injector, values, seed
):
    delta = fault(injector, values, "spike", seed) - values
    moved = delta[delta != 0]
    assert 1 <= len(moved) <= 3
    assert len(set(np.sign(moved))) == 1
    assert np.all((np.abs(moved) >= 5) & (np.abs(moved) <= 10))


@pytest.mark.parametrize("seed", range(5))
def test_drift_grows_from_zero_to_three_to_six_spreads(injector, values, seed):
    delta = fault(injector, values, "drift", seed) - values
    assert delta[0] == 0
    assert np.all(np.diff(np.abs(delta)) >= 0)
    assert 3 <= abs(delta[-1]) <= 6


def test_noise_changes_values_and_keeps_the_length(injector, values):
    out = fault(injector, values, "noise")
    assert len(out) == len(values)
    assert not np.array_equal(out, values)


@pytest.mark.parametrize("seed", range(5))
def test_oscillation_stays_within_four_spreads(injector, values, seed):
    delta = fault(injector, values, "oscillation", seed) - values
    assert np.abs(delta).max() <= 4
    assert not np.allclose(delta, delta[0])


@pytest.mark.parametrize("seed", range(5))
def test_spoof_shifts_the_whole_window_by_three_to_six_spreads(injector, values, seed):
    delta = fault(injector, values, "spoof", seed) - values
    assert np.allclose(delta, delta[0])
    assert 3 <= abs(delta[0]) <= 6


def test_ramp_is_a_straight_line(injector, values):
    out = fault(injector, values, "ramp")
    assert np.allclose(np.diff(out, 2), 0)


@pytest.mark.parametrize("seed", range(5))
def test_pattern_repeats_two_to_four_values(injector, values, seed):
    out = fault(injector, values, "pattern", seed)
    assert any(np.allclose(out[p:], out[:-p]) for p in (2, 3, 4))


@pytest.mark.parametrize("kind", ["sine", "uniform", "ramp", "pattern"])
def test_sine_and_uniform_stay_in_range(injector, values, kind):
    out = fault(injector, values, kind, value_range=(0.0, 5.0))
    assert out.min() >= 0.0
    assert out.max() <= 5.0


def test_unknown_kind_raises(injector, values):
    with pytest.raises(ValueError, match="bogus"):
        fault(injector, values, "bogus")


def run_inject(injector, values, targets, kinds, seed=0):
    return injector.inject(
        values,
        targets,
        ["t"] * len(targets),
        {"t": 1.0},
        {"t": RANGE},
        np.random.default_rng(seed),
        kinds,
    )


def test_inject_faults_the_configured_share():
    injector = FaultInjector(InjectionSettings(inject_share=0.1))
    values = np.arange(500.0)
    original = values.copy()
    targets = [np.arange(i * 10, i * 10 + 10) for i in range(50)]
    faulty, kinds = run_inject(injector, values, targets, ("spoof",))
    assert sum(kind != "" for kind in kinds) == 5
    for target, kind in zip(targets, kinds, strict=True):
        if kind == "":
            assert np.array_equal(faulty[target], values[target])
    assert np.array_equal(values, original)


def test_a_fault_that_changes_nothing_is_not_counted():
    injector = FaultInjector(InjectionSettings(inject_share=1.0))
    values = np.full(10, 3.0)
    _, kinds = run_inject(injector, values, [np.arange(10)], ("stuck",))
    assert kinds == [""]


def test_same_seed_same_injection():
    injector = FaultInjector(InjectionSettings(inject_share=0.5))
    values = np.random.default_rng(9).normal(size=200)
    targets = [np.arange(i * 10, i * 10 + 10) for i in range(20)]
    kinds = injector.settings.fault_kinds
    a = run_inject(injector, values, targets, kinds, seed=3)
    b = run_inject(injector, values, targets, kinds, seed=3)
    c = run_inject(injector, values, targets, kinds, seed=4)
    assert np.array_equal(a[0], b[0])
    assert a[1] == b[1]
    assert not np.array_equal(a[0], c[0])


def test_spreads_skip_short_and_flat_windows(injector):
    short_and_flat = [[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0], [1.0, 9.0]]
    windows = {"t": [np.array(w) for w in short_and_flat]}
    assert injector.within_window_spreads(windows)["t"] == pytest.approx(
        np.std([1.0, 2.0, 3.0, 4.0])
    )
    flat = {"t": [np.array([5.0, 5.0, 5.0, 5.0])]}
    assert injector.within_window_spreads(flat) == {"t": 0.0}
