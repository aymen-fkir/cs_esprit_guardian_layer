"""Chain dedup, normalization, features, decoupling and spatial deltas per window."""

import math

from guardian_layer.preprocessing.decoupling import METHOD_KEYS, decompose
from guardian_layer.preprocessing.deduplication import COUNTER_KEYS, deduplicate
from guardian_layer.preprocessing.features import (
    VALUE_KEYS,
    find_range,
    normalize,
    resample,
    sensor_series,
    value_features,
)
from guardian_layer.preprocessing.messages import Message, cluster_key
from guardian_layer.preprocessing.spatial import (
    SPATIAL_KEYS,
    SensorSummary,
    location,
    spatial_features,
)

# "none": on the Intel Lab data with subtle injected faults
# (research/decoupling/results.md) no decoupling method beats it beyond the noise for
# XGBoost (unseen-type PR-AUC 0.274 for none, 0.281-0.287 for the others). The wavelets
# lift Isolation Forest a little (0.154 db4, 0.145 haar vs 0.123 for none), but it stays
# close to chance. The ranking rule names fft, a tie with haar and db4 inside the noise
DEFAULT_METHOD = "none"


def feature_keys(method: str = DEFAULT_METHOD) -> tuple[str, ...]:
    """Every key Preprocessor.process returns per sensor, in a fixed order."""
    return (*VALUE_KEYS, *COUNTER_KEYS, *METHOD_KEYS[method], *SPATIAL_KEYS)


class Preprocessor:
    """Turn one 20 s window of messages into features per sensor.

    Will implement the Dev team's pre_processing interface once it is merged.
    """

    def __init__(self, method: str = DEFAULT_METHOD) -> None:
        if method not in METHOD_KEYS:
            raise ValueError(f"unknown decoupling method: {method}")
        self.method = method

    def process(self, window: list[Message]) -> dict[str, dict[str, float]]:
        """Map each sensor_id in the window to its features (keys: feature_keys)."""
        # precondition guard, not payload validation (that is upstream): one NaN or
        # inf would spread through the means and spatial deltas of the whole cluster
        finite = [m for m in window if math.isfinite(float(m["value"]))]
        unique, counters = deduplicate(finite)
        by_sensor: dict[str, list[Message]] = {}
        by_cluster: dict[str, list[Message]] = {}
        for message in unique:
            by_sensor.setdefault(message["sensor_id"], []).append(message)
            by_cluster.setdefault(cluster_key(message), []).append(message)

        features: dict[str, dict[str, float]] = {}
        summaries = []
        for sensor_id, messages in by_sensor.items():
            cluster = cluster_key(messages[0])
            value_range = find_range(messages, by_cluster[cluster])
            times, raw = sensor_series(messages)
            values = normalize(raw, value_range)
            features[sensor_id] = {
                **value_features(times, values, value_range is not None),
                **counters[sensor_id],
                **decompose(resample(times, values), self.method),
            }
            lat, lon = location(messages)
            summaries.append(
                SensorSummary(
                    sensor_id,
                    cluster,
                    lat,
                    lon,
                    float(values.mean()),
                    float(values[-1]),
                )
            )
        for sensor_id, spatial in spatial_features(summaries).items():
            features[sensor_id].update(spatial)
        return features
