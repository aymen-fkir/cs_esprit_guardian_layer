"""Preprocessing for #9: dedup, decoupling and features per 20 s window.

One class, ``PreProcess``: every stage is a method, and ``process`` chains
them (dedup, normalization, features, decoupling, spatial deltas) for one window.
Which decoupling method to keep was decided by the research notebook.
"""

import math
from datetime import UTC
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.utils.config import PreprocessSettings, get_settings
from guardian_layer.utils.schema import Sensor, SensorSummary

Array = npt.NDArray[np.float64]
Reading = Sensor


class PreProcess:
    """Turn one 20 s window of readings into features per sensor.

    Will implement the Dev team's pre_processing interface once it is merged.
    """

    def __init__(
        self, method: str | None = None, settings: PreprocessSettings | None = None
    ) -> None:
        self.settings = settings or get_settings().preprocess
        method = method or self.settings.default_method
        if method not in self.settings.method_keys:
            raise ValueError(f"unknown decoupling method: {method}")
        self.method = method

    # --- the chain ------------------------------------------------------------

    def feature_keys(self, method: str | None = None) -> tuple[str, ...]:
        """Every key PreProcess.process returns per sensor, in a fixed order."""
        cfg = self.settings
        return (
            *cfg.value_keys,
            *cfg.counter_keys,
            *cfg.method_keys[method or cfg.default_method],
            *cfg.spatial_keys,
        )

    def process(self, window: list[Reading]) -> dict[str, dict[str, float]]:
        """Map each sensor_id in the window to its features (keys: feature_keys)."""
        unique, counters = self.deduplicate(self.finite(window))
        by_sensor: dict[str, list[Reading]] = {}
        by_cluster: dict[str, list[Reading]] = {}
        for reading in unique:
            by_sensor.setdefault(reading.sensor_id, []).append(reading)
            by_cluster.setdefault(self.cluster_key(reading), []).append(reading)

        features: dict[str, dict[str, float]] = {}
        summaries = []
        for sensor_id, readings in by_sensor.items():
            cluster = self.cluster_key(readings[0])
            value_range = self.find_range(readings, by_cluster[cluster])
            times, raw = self.sensor_series(readings)
            values = self.normalize(raw, value_range)
            features[sensor_id] = {
                **self.value_features(times, values, value_range is not None),
                **counters[sensor_id],
                **Decompose(self.settings).caller(
                    self.method, self.resample(times, values)
                ),
            }
            lat, lon = self.location(readings)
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
        for sensor_id, spatial in self.spatial_features(summaries).items():
            features[sensor_id].update(spatial)
        return features

    # --- readings: fields of the Sensor readings a Buffer holds ---------------
    # ``metadata`` is optional and may be None, so every metadata read guards it.

    def finite(self, window: list[Reading]) -> list[Reading]:
        """The window without NaN or inf values (pydantic accepts both as floats)."""
        # precondition guard, not payload validation (that is upstream): one NaN or
        # inf would spread through the means and spatial deltas of the whole cluster
        return [reading for reading in window if math.isfinite(reading.value)]

    def cluster_key(self, reading: Reading) -> str:
        """Group of the sensor: its cluster_id."""
        return reading.cluster_id

    def timestamp_seconds(self, reading: Reading) -> float:
        """Timestamp as seconds since the epoch; no offset means UTC."""
        timestamp = reading.timestamp
        if timestamp.tzinfo is None:  # else Python reads it as the machine's local time
            timestamp = timestamp.replace(tzinfo=UTC)
        return timestamp.timestamp()

    # --- deduplication --------------------------------------------------------
    # Drop repeated readings within one window and count packet-level problems.
    # Stateless on purpose: consecutive 20 s windows overlap, so a reading
    # legitimately appears in two windows and must not be dropped the second time.

    def dedup_key(self, reading: Reading) -> tuple[Any, ...]:
        """(sensor_id, packet_order), or the exact content without metadata."""
        if reading.metadata is not None:
            return (reading.sensor_id, reading.metadata.packet_order)
        return (reading.sensor_id, reading.timestamp, reading.value)

    def deduplicate(
        self,
        window: list[Reading],
    ) -> tuple[list[Reading], dict[str, dict[str, float]]]:
        """Return the window without repeats, plus packet counters per sensor.

        ``window`` must be in arrival order; the first arrival of each key is kept.
        """
        seen: set[tuple[Any, ...]] = set()
        unique: list[Reading] = []
        counters: dict[str, dict[str, float]] = {}
        highest: dict[str, int] = {}  # highest packet_order seen so far, per sensor
        received: dict[str, set[int]] = {}  # in-sequence packet_orders, for gaps

        for reading in window:
            sensor_id = reading.sensor_id
            counts = counters.setdefault(
                sensor_id, dict.fromkeys(self.settings.counter_keys, 0.0)
            )
            key = self.dedup_key(reading)
            if key in seen:
                counts["duplicate_count"] += 1
                continue
            seen.add(key)

            if reading.metadata is None:
                unique.append(reading)
                continue
            order = reading.metadata.packet_order
            behind = highest.get(sensor_id, order) - order
            if behind > self.settings.out_of_order_tolerance:
                # counted only: its stale value and old timestamp would corrupt the
                # series, and its packet_order would fake a huge gap
                counts["replay_count"] += 1
                continue
            unique.append(reading)
            if behind > 0:
                counts["out_of_order_count"] += 1
            highest[sensor_id] = max(highest.get(sensor_id, order), order)
            received.setdefault(sensor_id, set()).add(order)

        for sensor_id, orders in received.items():
            ordered = sorted(orders)
            gaps = [
                after - before - 1
                for before, after in zip(ordered, ordered[1:], strict=False)
            ]
            counters[sensor_id]["packet_gap_max"] = float(max(gaps, default=0))
        return unique, counters

    # --- value features: one sensor's readings as a normalized series ---------

    def sensor_series(self, readings: list[Reading]) -> tuple[Array, Array]:
        """Timestamps (seconds) and raw values of one sensor, sorted by time."""
        pairs = sorted((self.timestamp_seconds(r), r.value) for r in readings)
        times = np.array([time for time, _ in pairs], dtype=np.float64)
        values = np.array([value for _, value in pairs], dtype=np.float64)
        return times, values

    def find_range(
        self, readings: list[Reading], cluster_readings: list[Reading]
    ) -> tuple[float, float] | None:
        """The sensor's own range, else its cluster's in this window, else None."""
        # if cluster peers report different ranges, the first found (arrival order)
        # wins; open question with the lead
        for reading in (*readings, *cluster_readings):
            if reading.metadata is None:
                continue
            low, high = reading.metadata.lower_range, reading.metadata.upper_range
            if low is not None and high is not None and high > low:
                return low, high
        return None

    def normalize(
        self, values: Array, value_range: tuple[float, float] | None
    ) -> Array:
        """Scale to 0-1 inside the range; else z-score within the window."""
        if value_range is not None:
            low, high = value_range
            return (values - low) / (high - low)
        if np.ptp(values) == 0:  # constant (std can be ~1e-17 from rounding, not 0)
            return np.zeros_like(values)
        return (values - values.mean()) / values.std()

    def resample(self, times: Array, values: Array) -> Array:
        """Values on a 1 s grid over the last max_span_seconds, gaps interpolated."""
        if len(values) < 2:
            return values.copy()
        start = max(times[0], times[-1] - self.settings.max_span_seconds)
        grid = np.arange(start, times[-1] + 0.5, 1.0)
        return np.interp(grid, times, values)

    def value_features(
        self, times: Array, values: Array, has_range: bool
    ) -> dict[str, float]:
        """Level, spread, change and flatline features of one normalized series."""
        features = cast(dict[str, float], dict.fromkeys(self.settings.value_keys, 0.0))
        features["sample_count"] = float(len(values))
        features["has_range"] = float(has_range)
        if len(values) == 0:
            return features
        features["mean"] = float(values.mean())
        features["variance"] = float(values.var())
        if len(values) >= self.settings.rolling_samples:
            windows = np.lib.stride_tricks.sliding_window_view(
                values, self.settings.rolling_samples
            )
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

    # --- spatial deltas: distance to the same-cluster neighbours --------------

    def location(self, readings: list[Reading]) -> tuple[float | None, float | None]:
        """First lat/lon pair found in the sensor's readings."""
        for reading in readings:
            if reading.metadata is None:
                continue
            lat, lon = reading.metadata.lat, reading.metadata.lon
            if lat is not None and lon is not None:
                return lat, lon
        return None, None

    def haversine_km(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Great-circle distance between two lat/lon points."""
        lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
        h = (
            math.sin((lat2 - lat1) / 2) ** 2
            + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
        )
        return 2 * self.settings.earth_radius_km * math.asin(math.sqrt(h))

    def neighbors(
        self, sensor: SensorSummary, sensors: list[SensorSummary]
    ) -> list[SensorSummary]:
        """The k nearest located same-cluster sensors, else the whole cluster."""
        peers = [
            peer
            for peer in sensors
            if peer.cluster == sensor.cluster and peer.sensor_id != sensor.sensor_id
        ]
        if sensor.lat is None or sensor.lon is None:
            return peers
        by_distance = sorted(
            (
                self.haversine_km(sensor.lat, sensor.lon, peer.lat, peer.lon),
                index,
                peer,
            )
            for index, peer in enumerate(peers)
            if peer.lat is not None and peer.lon is not None
        )
        if not by_distance:
            return peers
        return [peer for _, _, peer in by_distance[: self.settings.neighbors]]

    # ponytail: O(n^2) over sensors per window; index by cluster if windows grow large
    def spatial_features(
        self, sensors: list[SensorSummary]
    ) -> dict[str, dict[str, float]]:
        """Delta of each sensor's mean and last value against its neighbours."""
        result = {}
        for sensor in sensors:
            peers = self.neighbors(sensor, sensors)
            if not peers:
                result[sensor.sensor_id] = dict.fromkeys(
                    self.settings.spatial_keys, 0.0
                )
                continue
            result[sensor.sensor_id] = {
                "spatial_delta_mean": sensor.mean
                - sum(p.mean for p in peers) / len(peers),
                "spatial_delta_last": sensor.last
                - sum(p.last for p in peers) / len(peers),
                "neighbor_count": float(len(peers)),
            }
        return result
