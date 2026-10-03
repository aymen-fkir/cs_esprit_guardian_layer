import numpy as np
import pytest

from guardian_layer.preprocessing.decoupling import METHOD_KEYS, decompose

SECONDS = np.arange(16, dtype=float)


@pytest.mark.parametrize("method", ["fft", "haar"])
def test_constant_signal_has_no_component_energy(method):
    features = decompose(np.full(16, 0.5), method)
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
