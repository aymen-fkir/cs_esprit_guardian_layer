"""Preprocessing for #9: dedup, decoupling and features per 20 s window.

One class, ``PreProcess``: every stage is a static method, and ``process`` chains
them (dedup, normalization, features, decoupling, spatial deltas) for one window.
Which decoupling method to keep was decided by the research notebook.
"""

import math
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import pywt  # type: ignore[import-untyped]

Array = npt.NDArray[np.float64]
Message = dict[str, Any]

# "none": on the Intel Lab data with subtle injected faults
# (research/decoupling/results.md) no decoupling method beats it beyond the noise for
# XGBoost (unseen-type PR-AUC 0.274 for none, 0.281-0.287 for the others). The wavelets
# lift Isolation Forest a little (0.154 db4, 0.145 haar vs 0.123 for none), but it stays
# close to chance. The ranking rule names fft, a tie with haar and db4 inside the noise
DEFAULT_METHOD = "none"

# decoupling
MIN_SAMPLES = 4  # fewer readings than this give all-zero decoupling features
HAAR_LEVELS = 3  # also used for db4
METHOD_KEYS: dict[str, tuple[str, ...]] = {
    "none": (),
    "fft": ("fft_low", "fft_mid", "fft_high", "fft_peak"),
    "haar": ("haar_d1_energy", "haar_d2_energy", "haar_d3_energy", "haar_d1_max_abs"),
    "db4": ("db4_d1_energy", "db4_d2_energy", "db4_d3_energy", "db4_d1_max_abs"),
    "ssa": ("ssa_trend", "ssa_oscillation", "ssa_noise", "ssa_first_ratio"),
}

# deduplication
COUNTER_KEYS = (
    "duplicate_count",
    "out_of_order_count",
    "replay_count",
    "packet_gap_max",
)
# packet_order this far behind the highest seen is reordering; further is a replay
OUT_OF_ORDER_TOLERANCE = 2

# value features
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

# spatial deltas
SPATIAL_KEYS = ("spatial_delta_mean", "spatial_delta_last", "neighbor_count")
NEIGHBORS = 5  # k nearest, from the report's k-NN (k = 5)
EARTH_RADIUS_KM = 6371.0


@dataclass(frozen=True)
class SensorSummary:
    """What the spatial step needs from one sensor's normalized window."""

    sensor_id: str
    cluster: str
    lat: float | None
    lon: float | None
    mean: float
    last: float


class PreProcess:
    """Turn one 20 s window of messages into features per sensor.

    Will implement the Dev team's pre_processing interface once it is merged.
    """

    def __init__(self, method: str = DEFAULT_METHOD) -> None:
        if method not in METHOD_KEYS:
            raise ValueError(f"unknown decoupling method: {method}")
        self.method = method

    # --- the chain ------------------------------------------------------------

    @staticmethod
    def feature_keys(method: str = DEFAULT_METHOD) -> tuple[str, ...]:
        """Every key PreProcess.process returns per sensor, in a fixed order."""
        return (*VALUE_KEYS, *COUNTER_KEYS, *METHOD_KEYS[method], *SPATIAL_KEYS)

    def process(self, window: list[Message]) -> dict[str, dict[str, float]]:
        """Map each sensor_id in the window to its features (keys: feature_keys)."""
        # precondition guard, not payload validation (that is upstream): one NaN or
        # inf would spread through the means and spatial deltas of the whole cluster
        finite = [m for m in window if math.isfinite(float(m["value"]))]
        unique, counters = PreProcess.deduplicate(finite)
        by_sensor: dict[str, list[Message]] = {}
        by_cluster: dict[str, list[Message]] = {}
        for message in unique:
            by_sensor.setdefault(message["sensor_id"], []).append(message)
            by_cluster.setdefault(PreProcess.cluster_key(message), []).append(message)

        features: dict[str, dict[str, float]] = {}
        summaries = []
        for sensor_id, messages in by_sensor.items():
            cluster = PreProcess.cluster_key(messages[0])
            value_range = PreProcess.find_range(messages, by_cluster[cluster])
            times, raw = PreProcess.sensor_series(messages)
            values = PreProcess.normalize(raw, value_range)
            features[sensor_id] = {
                **PreProcess.value_features(times, values, value_range is not None),
                **counters[sensor_id],
                **PreProcess.decompose(PreProcess.resample(times, values), self.method),
            }
            lat, lon = PreProcess.location(messages)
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
        for sensor_id, spatial in PreProcess.spatial_features(summaries).items():
            features[sensor_id].update(spatial)
        return features

    # --- messages: read fields from telemetry messages (plain dicts) ----------
    # All of ``metadata`` is optional and may be missing entirely, so every metadata
    # read goes through ``metadata_field``.

    @staticmethod
    def metadata_field(message: Message, key: str) -> Any:
        """Value of ``metadata[key]``, or None when metadata or the key is missing."""
        metadata = message.get("metadata") or {}
        return metadata.get(key)

    @staticmethod
    def cluster_key(message: Message) -> str:
        """Group of the sensor: cluster_id, else metadata.type, else its own id."""
        cluster = message.get("cluster_id") or PreProcess.metadata_field(
            message, "type"
        )
        return str(cluster or message["sensor_id"])

    @staticmethod
    def timestamp_seconds(message: Message) -> float:
        """ISO 8601 timestamp as seconds since the epoch; no offset means UTC."""
        parsed = datetime.fromisoformat(message["timestamp"])
        if parsed.tzinfo is None:  # else Python reads it as the machine's local time
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.timestamp()

    # --- deduplication --------------------------------------------------------
    # Drop repeated messages within one window and count packet-level problems.
    # Stateless on purpose: consecutive 20 s windows overlap, so a message
    # legitimately appears in two windows and must not be dropped the second time.

    @staticmethod
    def dedup_key(message: Message) -> tuple[Any, ...]:
        """(sensor_id, packet_order), or the exact content without a packet_order."""
        order = PreProcess.metadata_field(message, "packet_order")
        if order is not None:
            return (message["sensor_id"], order)
        return (message["sensor_id"], message["timestamp"], message["value"])

    @staticmethod
    def deduplicate(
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
            counts = counters.setdefault(sensor_id, dict.fromkeys(COUNTER_KEYS, 0.0))
            key = PreProcess.dedup_key(message)
            if key in seen:
                counts["duplicate_count"] += 1
                continue
            seen.add(key)

            order = PreProcess.metadata_field(message, "packet_order")
            if order is None:
                unique.append(message)
                continue
            behind = highest.get(sensor_id, order) - order
            if behind > OUT_OF_ORDER_TOLERANCE:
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

    @staticmethod
    def sensor_series(messages: list[Message]) -> tuple[Array, Array]:
        """Timestamps (seconds) and raw values of one sensor, sorted by time."""
        pairs = sorted(
            (PreProcess.timestamp_seconds(m), float(m["value"])) for m in messages
        )
        times = np.array([time for time, _ in pairs], dtype=np.float64)
        values = np.array([value for _, value in pairs], dtype=np.float64)
        return times, values

    @staticmethod
    def find_range(
        messages: list[Message], cluster_messages: list[Message]
    ) -> tuple[float, float] | None:
        """The sensor's own range, else its cluster's in this window, else None."""
        # if cluster peers report different ranges, the first found (arrival order)
        # wins; open question with the lead
        for message in (*messages, *cluster_messages):
            low = PreProcess.metadata_field(message, "lower_range")
            high = PreProcess.metadata_field(message, "upper_range")
            if low is not None and high is not None and high > low:
                return float(low), float(high)
        return None

    @staticmethod
    def normalize(values: Array, value_range: tuple[float, float] | None) -> Array:
        """Scale to 0-1 inside the range; else z-score within the window."""
        if value_range is not None:
            low, high = value_range
            return (values - low) / (high - low)
        if np.ptp(values) == 0:  # constant (std can be ~1e-17 from rounding, not 0)
            return np.zeros_like(values)
        return (values - values.mean()) / values.std()

    @staticmethod
    def resample(times: Array, values: Array) -> Array:
        """Values on a 1 s grid over the last MAX_SPAN_SECONDS, gaps interpolated."""
        if len(values) < 2:
            return values.copy()
        start = max(times[0], times[-1] - MAX_SPAN_SECONDS)
        grid = np.arange(start, times[-1] + 0.5, 1.0)
        return np.interp(grid, times, values)

    @staticmethod
    def value_features(
        times: Array, values: Array, has_range: bool
    ) -> dict[str, float]:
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

    # --- signal decoupling: decompose a series into components ----------------
    # Each method returns fixed keys so one model can take any sensor type.

    @staticmethod
    def fft_features(values: Array) -> dict[str, float]:
        """Energy share in low/mid/high thirds of the spectrum, and the peak."""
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

    @staticmethod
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

    @staticmethod
    def db4_features(values: Array) -> dict[str, float]:
        """Daubechies-4 wavelet detail energy per level, and the level-1 maximum."""
        features = dict.fromkeys(METHOD_KEYS["db4"], 0.0)
        if np.ptp(values) == 0:  # constant: all details are zero
            return features
        window = values[-(2 ** int(np.log2(len(values)))) :]  # last 2^k samples
        levels = min(HAAR_LEVELS, int(np.log2(len(window))))
        # db4's filter is 8 long, so short windows exceed pywt's "safe" level; smooth
        # mode extrapolates the edges linearly, so a steady trend gives no edge
        # artefact
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Level value", category=UserWarning
            )
            coefficients = pywt.wavedec(window, "db4", mode="smooth", level=levels)
        details = coefficients[:0:-1]  # cD1 (finest) first
        for level, detail in enumerate(details, start=1):
            features[f"db4_d{level}_energy"] = float(np.mean(detail**2))
        features["db4_d1_max_abs"] = float(np.abs(details[0]).max())
        return features

    @staticmethod
    def ssa_features(values: Array) -> dict[str, float]:
        """Singular spectrum analysis: energy share of trend, oscillation and noise."""
        features = dict.fromkeys(METHOD_KEYS["ssa"], 0.0)
        if np.ptp(values) == 0:  # constant: nothing to decompose
            return features
        centered = values - values.mean()  # otherwise component 1 is just the level
        trajectory = np.lib.stride_tricks.sliding_window_view(
            centered, len(values) // 2
        )
        sigma = np.linalg.svd(trajectory, compute_uv=False)
        energy = sigma**2
        total = energy.sum()
        features["ssa_trend"] = float(energy[0] / total)
        features["ssa_oscillation"] = float(energy[1:3].sum() / total)
        features["ssa_noise"] = float(energy[3:].sum() / total)
        features["ssa_first_ratio"] = float(sigma[0] / sigma.sum())
        return features

    @staticmethod
    def decompose(values: Array, method: str) -> dict[str, float]:
        """Decoupling features of a 1-second-grid series with the given method."""
        if method not in METHOD_KEYS:
            raise ValueError(f"unknown decoupling method: {method}")
        if method == "none" or len(values) < MIN_SAMPLES:
            return dict.fromkeys(METHOD_KEYS[method], 0.0)
        features: dict[str, float] = getattr(PreProcess, f"{method}_features")(values)
        return features

    # --- spatial deltas: distance to the same-cluster neighbours --------------

    @staticmethod
    def location(messages: list[Message]) -> tuple[float | None, float | None]:
        """First lat/lon pair found in the sensor's messages."""
        for message in messages:
            lat = PreProcess.metadata_field(message, "lat")
            lon = PreProcess.metadata_field(message, "lon")
            if lat is not None and lon is not None:
                return float(lat), float(lon)
        return None, None

    @staticmethod
    def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Great-circle distance between two lat/lon points."""
        lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
        h = (
            math.sin((lat2 - lat1) / 2) ** 2
            + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
        )
        return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))

    @staticmethod
    def neighbors(
        sensor: SensorSummary, sensors: list[SensorSummary]
    ) -> list[SensorSummary]:
        """5 nearest located same-cluster sensors, else the whole cluster."""
        peers = [
            peer
            for peer in sensors
            if peer.cluster == sensor.cluster and peer.sensor_id != sensor.sensor_id
        ]
        if sensor.lat is None or sensor.lon is None:
            return peers
        by_distance = sorted(
            (
                PreProcess.haversine_km(sensor.lat, sensor.lon, peer.lat, peer.lon),
                index,
                peer,
            )
            for index, peer in enumerate(peers)
            if peer.lat is not None and peer.lon is not None
        )
        if not by_distance:
            return peers
        return [peer for _, _, peer in by_distance[:NEIGHBORS]]

    # ponytail: O(n^2) over sensors per window; index by cluster if windows grow large
    @staticmethod
    def spatial_features(sensors: list[SensorSummary]) -> dict[str, dict[str, float]]:
        """Delta of each sensor's mean and last value against its neighbours."""
        result = {}
        for sensor in sensors:
            peers = PreProcess.neighbors(sensor, sensors)
            if not peers:
                result[sensor.sensor_id] = dict.fromkeys(SPATIAL_KEYS, 0.0)
                continue
            result[sensor.sensor_id] = {
                "spatial_delta_mean": sensor.mean
                - sum(p.mean for p in peers) / len(peers),
                "spatial_delta_last": sensor.last
                - sum(p.last for p in peers) / len(peers),
                "neighbor_count": float(len(peers)),
            }
        return result
