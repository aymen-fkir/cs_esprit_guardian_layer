"""Preprocessing for #9: dedup, decoupling and features per 20 s window.

One class, ``PreProcess``: every stage is a method, and ``process`` chains
them (dedup, normalization, features, decoupling, spatial deltas) for one window.
Which decoupling method to keep was decided by the research notebook.
"""

import math
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import numpy.typing as npt

from guardian_layer.pipelines.decompose import Decompose
from guardian_layer.utils.config import PreprocessSettings, get_settings
from guardian_layer.utils.schema import SensorSummary

Array = npt.NDArray[np.float64]
Message = dict[str, Any]


class PreProcess:
    """Turn one 20 s window of messages into features per sensor.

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

    def process(self, window: list[Message]) -> dict[str, dict[str, float]]:
        """Map each sensor_id in the window to its features (keys: feature_keys)."""
        # precondition guard, not payload validation (that is upstream): one NaN or
        # inf would spread through the means and spatial deltas of the whole cluster
        finite = [m for m in window if math.isfinite(float(m["value"]))]
        unique, counters = self.deduplicate(finite)
        by_sensor: dict[str, list[Message]] = {}
        by_cluster: dict[str, list[Message]] = {}
        for message in unique:
            by_sensor.setdefault(message["sensor_id"], []).append(message)
            by_cluster.setdefault(self.cluster_key(message), []).append(message)

        features: dict[str, dict[str, float]] = {}
        summaries = []
        for sensor_id, messages in by_sensor.items():
            cluster = self.cluster_key(messages[0])
            value_range = self.find_range(messages, by_cluster[cluster])
            times, raw = self.sensor_series(messages)
            values = self.normalize(raw, value_range)
            features[sensor_id] = {
                **self.value_features(times, values, value_range is not None),
                **counters[sensor_id],
                **Decompose(self.settings).caller(
                    self.method, self.resample(times, values)
                ),
            }
            lat, lon = self.location(messages)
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

    # --- messages: read fields from telemetry messages (plain dicts) ----------
    # All of ``metadata`` is optional and may be missing entirely, so every metadata
    # read goes through ``metadata_field``.

    def metadata_field(self, message: Message, key: str) -> Any:
        """Value of ``metadata[key]``, or None when metadata or the key is missing."""
        metadata = message.get("metadata") or {}
        return metadata.get(key)

    def cluster_key(self, message: Message) -> str:
        """Group of the sensor: cluster_id, else metadata.type, else its own id."""
        cluster = message.get("cluster_id") or self.metadata_field(message, "type")
        return str(cluster or message["sensor_id"])

    def timestamp_seconds(self, message: Message) -> float:
        """ISO 8601 timestamp as seconds since the epoch; no offset means UTC."""
        parsed = datetime.fromisoformat(message["timestamp"])
        if parsed.tzinfo is None:  # else Python reads it as the machine's local time
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()

    # --- deduplication --------------------------------------------------------
    # Drop repeated messages within one window and count packet-level problems.
    # Stateless on purpose: consecutive 20 s windows overlap, so a message
    # legitimately appears in two windows and must not be dropped the second time.

    def dedup_key(self, message: Message) -> tuple[Any, ...]:
        """(sensor_id, packet_order), or the exact content without a packet_order."""
        order = self.metadata_field(message, "packet_order")
        if order is not None:
            return (message["sensor_id"], order)
        return (message["sensor_id"], message["timestamp"], message["value"])

    def deduplicate(
        self,
        window: list[Message],
    ) -> tuple[list[Message], dict[str, dict[str, float]]]:
        """Return the window without repeats, plus packet counters per sensor.

        ``window`` must be in arrival order; the first arrival of each key is kept.
        """
        seen: set[tuple[Any, ...]] = set()
        unique: list[Message] = []
        counters: dict[str, dict[str, float]] = {}
        highest: dict[str, int] = {}  # highest packet_order seen so far, per sensor
        received: dict[str, set[int]] = {}  # in-sequence packet_orders, for gaps

        for message in window:
            sensor_id = message["sensor_id"]
            counts = counters.setdefault(
                sensor_id, dict.fromkeys(self.settings.counter_keys, 0.0)
            )
            key = self.dedup_key(message)
            if key in seen:
                counts["duplicate_count"] += 1
                continue
            seen.add(key)

            order = self.metadata_field(message, "packet_order")
            if order is None:
                unique.append(message)
                continue
            behind = highest.get(sensor_id, order) - order
            if behind > self.settings.out_of_order_tolerance:
                # counted only: its stale value and old timestamp would corrupt the
                # series, and its packet_order would fake a huge gap
                counts["replay_count"] += 1
                continue
            unique.append(message)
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

    def sensor_series(self, messages: list[Message]) -> tuple[Array, Array]:
        """Timestamps (seconds) and raw values of one sensor, sorted by time."""
        pairs = sorted((self.timestamp_seconds(m), float(m["value"])) for m in messages)
        times = np.array([time for time, _ in pairs], dtype=np.float64)
        values = np.array([value for _, value in pairs], dtype=np.float64)
        return times, values

    def find_range(
        self, messages: list[Message], cluster_messages: list[Message]
    ) -> tuple[float, float] | None:
        """The sensor's own range, else its cluster's in this window, else None."""
        # if cluster peers report different ranges, the first found (arrival order)
        # wins; open question with the lead
        for message in (*messages, *cluster_messages):
            low = self.metadata_field(message, "lower_range")
            high = self.metadata_field(message, "upper_range")
            if low is not None and high is not None and high > low:
                return float(low), float(high)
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

    def location(self, messages: list[Message]) -> tuple[float | None, float | None]:
        """First lat/lon pair found in the sensor's messages."""
        for message in messages:
            lat = self.metadata_field(message, "lat")
            lon = self.metadata_field(message, "lon")
            if lat is not None and lon is not None:
                return float(lat), float(lon)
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
