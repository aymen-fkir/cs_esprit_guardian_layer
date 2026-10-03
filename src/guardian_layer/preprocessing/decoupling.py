"""Signal decoupling: decompose a series into components, summarized as numbers.

Each method returns fixed keys so one model can take any sensor type. Which method
to keep is decided by research/decoupling/compare.py.
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

Array = npt.NDArray[np.float64]

MIN_SAMPLES = 4  # fewer readings than this give all-zero decoupling features
HAAR_LEVELS = 3
METHOD_KEYS: dict[str, tuple[str, ...]] = {
    "none": (),
    "fft": ("fft_low", "fft_mid", "fft_high", "fft_peak"),
    "haar": ("haar_d1_energy", "haar_d2_energy", "haar_d3_energy", "haar_d1_max_abs"),
}


def fft_features(values: Array) -> dict[str, float]:
    """Energy share in low/mid/high thirds of the spectrum, and the peak frequency."""
    features = dict.fromkeys(METHOD_KEYS["fft"], 0.0)
    if np.ptp(values) == 0:  # constant (mean removal can leave ~1e-17 noise)
        return features
    energy = np.abs(np.fft.rfft(values - values.mean()))[1:] ** 2  # drop DC
    total = energy.sum()
    if total == 0:  # constant signal
        return features
    low, mid, high = np.array_split(energy, 3)
    features["fft_low"] = float(low.sum() / total)
    features["fft_mid"] = float(mid.sum() / total)
    features["fft_high"] = float(high.sum() / total)
    # bin i+1 of n/2 is the fraction of the Nyquist frequency
    features["fft_peak"] = float((energy.argmax() + 1) / (len(values) / 2))
    return features


def haar_features(values: Array) -> dict[str, float]:
    """Haar wavelet detail energy per level, and the largest level-1 detail."""
    features = dict.fromkeys(METHOD_KEYS["haar"], 0.0)
    approx = values[-(2 ** int(np.log2(len(values)))) :]  # last 2^k samples
    for level in range(1, HAAR_LEVELS + 1):
        if len(approx) < 2:
            break
        pairs = approx.reshape(-1, 2)
        detail = (pairs[:, 0] - pairs[:, 1]) / np.sqrt(2)
        approx = (pairs[:, 0] + pairs[:, 1]) / np.sqrt(2)
        features[f"haar_d{level}_energy"] = float(np.mean(detail**2))
        if level == 1:
            features["haar_d1_max_abs"] = float(np.abs(detail).max())
    return features


DECOMPOSERS: dict[str, Callable[[Array], dict[str, float]]] = {
    "fft": fft_features,
    "haar": haar_features,
}


def decompose(values: Array, method: str) -> dict[str, float]:
    """Decoupling features of a 1-second-grid series with the given method."""
    if method not in METHOD_KEYS:
        raise ValueError(f"unknown decoupling method: {method}")
    if method == "none" or len(values) < MIN_SAMPLES:
        return dict.fromkeys(METHOD_KEYS[method], 0.0)
    return DECOMPOSERS[method](values)
