import numpy as np
import pytest

from guardian_layer.preprocessing.decoupling import METHOD_KEYS, decompose

SECONDS = np.arange(16, dtype=float)


@pytest.mark.parametrize("method", ["fft", "haar", "db4", "ssa"])
@pytest.mark.parametrize("value", [0.5, 0.1])
def test_constant_signal_has_no_component_energy(method, value):
    features = decompose(np.full(16, value), method)
    assert all(value == 0.0 for value in features.values())


@pytest.mark.parametrize("method", list(METHOD_KEYS))
def test_keys_are_fixed_per_method_even_with_too_few_samples(method):
    assert tuple(decompose(np.array([0.1, 0.9]), method)) == METHOD_KEYS[method]
    assert tuple(decompose(np.sin(SECONDS), method)) == METHOD_KEYS[method]


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError):
        decompose(SECONDS, "wavelet9000")


def test_fft_puts_slow_and_fast_signals_in_different_bands():
    slow = decompose(np.sin(2 * np.pi * SECONDS / 16), "fft")
    fast = decompose(np.where(SECONDS % 2 == 0, 1.0, -1.0), "fft")  # Nyquist
    assert slow["fft_low"] > 0.9
    assert fast["fft_high"] > 0.9
    assert fast["fft_peak"] == pytest.approx(1.0)


def test_haar_spots_a_single_spike():
    smooth = np.linspace(0.3, 0.5, 16)
    spiky = smooth.copy()
    spiky[9] += 0.5
    assert decompose(spiky, "haar")["haar_d1_max_abs"] > 0.3
    assert decompose(smooth, "haar")["haar_d1_max_abs"] < 0.01


@pytest.mark.parametrize("value", [0.1, 0.7])
def test_fft_ignores_rounding_noise_on_a_constant_signal(value):
    features = decompose(np.full(7, value), "fft")
    assert all(feature == 0.0 for feature in features.values())


def test_db4_spots_a_single_spike():
    smooth = np.linspace(0.3, 0.5, 16)
    spiky = smooth.copy()
    spiky[9] += 0.5
    spike = decompose(spiky, "db4")["db4_d1_max_abs"]
    assert spike > 0.25
    assert decompose(smooth, "db4")["db4_d1_max_abs"] < spike / 4


def test_db4_fills_only_the_levels_a_short_window_has():
    features = decompose(np.array([0.1, 0.4, 0.2, 0.9, 0.3]), "db4")  # last 4 used
    assert features["db4_d1_energy"] > 0
    assert features["db4_d3_energy"] == 0.0


def test_ssa_shares_sum_to_one_and_separate_noise_from_smooth_signals():
    smooth = decompose(np.linspace(0.3, 0.5, 16), "ssa")
    noisy = decompose(np.random.default_rng(0).normal(size=16), "ssa")
    for features in (smooth, noisy):
        shares = features["ssa_trend"] + features["ssa_oscillation"]
        assert shares + features["ssa_noise"] == pytest.approx(1.0)
    assert smooth["ssa_noise"] < 0.01
    assert noisy["ssa_noise"] > 0.3


def test_db4_ignores_a_steady_trend():
    features = decompose(np.linspace(0.0, 1.0, 16), "db4")
    assert features["db4_d1_max_abs"] < 0.01
    assert features["db4_d2_energy"] < 0.01
