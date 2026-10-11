"""Turn one sensor's readings into a normalized series and value features."""

from typing import cast

import numpy as np
import numpy.typing as npt

from guardian_layer.preprocessing.messages import (
    Message,
    metadata_field,
    timestamp_seconds,
)

Array = npt.NDArray[np.float64]

VALUE_KEYS = (
    "sample_count",
    "has_range",
    "mean",
    "variance",
    "rolling_variance_max",
    "rate_of_change_mean_abs",
    "rate_of_change_max_abs",
    "flatline_ratio",
)
ROLLING_SAMPLES = 5  # sub-window length for rolling variance
# the window length: a replay without packet_order (or a bad clock) can carry a
# timestamp years old, and a 1 s grid back to it would need gigabytes
MAX_SPAN_SECONDS = 20


def sensor_series(messages: list[Message]) -> tuple[Array, Array]:
    """Timestamps (seconds) and raw values of one sensor, sorted by time."""
    pairs = sorted((timestamp_seconds(m), float(m["value"])) for m in messages)
    times = np.array([time for time, _ in pairs], dtype=np.float64)
    values = np.array([value for _, value in pairs], dtype=np.float64)
    return times, values


def find_range(
    messages: list[Message], cluster_messages: list[Message]
) -> tuple[float, float] | None:
    """The sensor's own range, else one from its cluster in this window, else None."""
    # if cluster peers report different ranges, the first found (arrival order) wins;
    # open question with the lead
    for message in (*messages, *cluster_messages):
        low = metadata_field(message, "lower_range")
        high = metadata_field(message, "upper_range")
        if low is not None and high is not None and high > low:
            return float(low), float(high)
    return None


def normalize(values: Array, value_range: tuple[float, float] | None) -> Array:
    """Scale to 0-1 inside the range; without a range, z-score within the window."""
    if value_range is not None:
        low, high = value_range
        return (values - low) / (high - low)
    if np.ptp(values) == 0:  # constant (std can be ~1e-17 from rounding, not 0)
        return np.zeros_like(values)
    return (values - values.mean()) / values.std()


def resample(times: Array, values: Array) -> Array:
    """Values on a 1-second grid over the last MAX_SPAN_SECONDS, gaps interpolated."""
    if len(values) < 2:
        return values.copy()
    start = max(times[0], times[-1] - MAX_SPAN_SECONDS)
    grid = np.arange(start, times[-1] + 0.5, 1.0)
    return np.interp(grid, times, values)


def value_features(times: Array, values: Array, has_range: bool) -> dict[str, float]:
    """Level, spread, change and flatline features of one normalized series."""
    features = cast(dict[str, float], dict.fromkeys(VALUE_KEYS, 0.0))
    features["sample_count"] = float(len(values))
    features["has_range"] = float(has_range)
    if len(values) == 0:
        return features
    features["mean"] = float(values.mean())
    features["variance"] = float(values.var())
    if len(values) >= ROLLING_SAMPLES:
        windows = np.lib.stride_tricks.sliding_window_view(values, ROLLING_SAMPLES)
        features["rolling_variance_max"] = float(windows.var(axis=1).max())
    if len(values) >= 2:
        steps, changes = np.diff(times), np.diff(values)
        moving = steps > 0
        if moving.any():
            rates = np.abs(changes[moving] / steps[moving])
            features["rate_of_change_mean_abs"] = float(rates.mean())
            features["rate_of_change_max_abs"] = float(rates.max())
        features["flatline_ratio"] = float(np.mean(changes == 0))
    return features
