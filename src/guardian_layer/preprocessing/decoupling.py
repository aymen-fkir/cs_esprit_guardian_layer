"""Signal decoupling: decompose a series into components, summarized as numbers.

Each method returns fixed keys so one model can take any sensor type. Which method
to keep is decided by research/decoupling/compare.py.
"""

import warnings
from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pywt  # type: ignore[import-untyped]

Array = npt.NDArray[np.float64]

MIN_SAMPLES = 4  # fewer readings than this give all-zero decoupling features
HAAR_LEVELS = 3  # also used for db4
METHOD_KEYS: dict[str, tuple[str, ...]] = {
    "none": (),
    "fft": ("fft_low", "fft_mid", "fft_high", "fft_peak"),
    "haar": ("haar_d1_energy", "haar_d2_energy", "haar_d3_energy", "haar_d1_max_abs"),
    "db4": ("db4_d1_energy", "db4_d2_energy", "db4_d3_energy", "db4_d1_max_abs"),
    "ssa": ("ssa_trend", "ssa_oscillation", "ssa_noise", "ssa_first_ratio"),
}


def fft_features(values: Array) -> dict[str, float]:
    """Energy share in low/mid/high thirds of the spectrum, and the peak frequency."""
    features = dict.fromkeys(METHOD_KEYS["fft"], 0.0)
    if np.ptp(values) == 0:  # constant (mean removal can leave ~1e-17 noise)
        return features
    energy = np.abs(np.fft.rfft(values - values.mean()))[1:] ** 2  # drop DC
    total = energy.sum()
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


def db4_features(values: Array) -> dict[str, float]:
    """Daubechies-4 wavelet detail energy per level, and the largest level-1 detail."""
    features = dict.fromkeys(METHOD_KEYS["db4"], 0.0)
    if np.ptp(values) == 0:  # constant: all details are zero
        return features
    window = values[-(2 ** int(np.log2(len(values)))) :]  # last 2^k samples
    levels = min(HAAR_LEVELS, int(np.log2(len(window))))
    # db4's filter is 8 long, so short windows exceed pywt's "safe" level; smooth mode
    # extrapolates the edges linearly, so a steady trend gives no edge artefact
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Level value", category=UserWarning)
        coefficients = pywt.wavedec(window, "db4", mode="smooth", level=levels)
    details = coefficients[:0:-1]  # cD1 (finest) first
    for level, detail in enumerate(details, start=1):
        features[f"db4_d{level}_energy"] = float(np.mean(detail**2))
    features["db4_d1_max_abs"] = float(np.abs(details[0]).max())
    return features


def ssa_features(values: Array) -> dict[str, float]:
    """Singular spectrum analysis: energy share of trend, oscillation and noise."""
    features = dict.fromkeys(METHOD_KEYS["ssa"], 0.0)
    if np.ptp(values) == 0:  # constant: nothing to decompose
        return features
    centered = values - values.mean()  # otherwise component 1 is just the level
    trajectory = np.lib.stride_tricks.sliding_window_view(centered, len(values) // 2)
    sigma = np.linalg.svd(trajectory, compute_uv=False)
    energy = sigma**2
    total = energy.sum()
    features["ssa_trend"] = float(energy[0] / total)
    features["ssa_oscillation"] = float(energy[1:3].sum() / total)
    features["ssa_noise"] = float(energy[3:].sum() / total)
    features["ssa_first_ratio"] = float(sigma[0] / sigma.sum())
    return features


DECOMPOSERS: dict[str, Callable[[Array], dict[str, float]]] = {
    "fft": fft_features,
    "haar": haar_features,
    "db4": db4_features,
    "ssa": ssa_features,
}


def decompose(values: Array, method: str) -> dict[str, float]:
    """Decoupling features of a 1-second-grid series with the given method."""
    if method not in METHOD_KEYS:
        raise ValueError(f"unknown decoupling method: {method}")
    if method == "none" or len(values) < MIN_SAMPLES:
        return dict.fromkeys(METHOD_KEYS[method], 0.0)
    return DECOMPOSERS[method](values)
