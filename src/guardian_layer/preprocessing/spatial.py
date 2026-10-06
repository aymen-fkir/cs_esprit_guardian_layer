"""Spatial deltas: how far each sensor sits from its same-cluster neighbours."""

import math
from dataclasses import dataclass

from guardian_layer.preprocessing.messages import Message, metadata_field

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


def location(messages: list[Message]) -> tuple[float | None, float | None]:
    """First lat/lon pair found in the sensor's messages."""
    for message in messages:
        lat = metadata_field(message, "lat")
        lon = metadata_field(message, "lon")
        if lat is not None and lon is not None:
            return float(lat), float(lon)
    return None, None


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points."""
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    h = (
        math.sin((lat2 - lat1) / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(h))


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
        (haversine_km(sensor.lat, sensor.lon, peer.lat, peer.lon), index, peer)
        for index, peer in enumerate(peers)
        if peer.lat is not None and peer.lon is not None
    )
    if not by_distance:
        return peers
    return [peer for _, _, peer in by_distance[:NEIGHBORS]]


# ponytail: O(n^2) over sensors per window; index by cluster if windows grow large
def spatial_features(sensors: list[SensorSummary]) -> dict[str, dict[str, float]]:
    """Delta of each sensor's mean and last value against its neighbours' average."""
    result = {}
    for sensor in sensors:
        peers = neighbors(sensor, sensors)
        if not peers:
            result[sensor.sensor_id] = dict.fromkeys(SPATIAL_KEYS, 0.0)
            continue
        result[sensor.sensor_id] = {
            "spatial_delta_mean": sensor.mean - sum(p.mean for p in peers) / len(peers),
            "spatial_delta_last": sensor.last - sum(p.last for p in peers) / len(peers),
            "neighbor_count": float(len(peers)),
        }
    return result
