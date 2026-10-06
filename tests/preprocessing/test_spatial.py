import pytest
from message_factory import make_message

from guardian_layer.preprocessing.spatial import (
    SPATIAL_KEYS,
    SensorSummary,
    location,
    neighbors,
    spatial_features,
)


def summary(sensor_id, mean=0.5, last=0.5, lat=36.79, lon=10.18, cluster="water"):
    return SensorSummary(sensor_id, cluster, lat, lon, mean, last)


def test_location_skips_messages_without_coordinates():
    messages = [make_message(lat=None, lon=None), make_message(lat=1.0, lon=2.0)]
    assert location(messages) == (1.0, 2.0)
    assert location([make_message(with_metadata=False)]) == (None, None)


def test_neighbors_are_the_five_nearest_in_the_cluster():
    center = summary("center")
    peers = [summary(f"p{i}", lat=36.79 + i * 0.001) for i in range(1, 8)]
    other_cluster = summary("far", lat=36.79, cluster="rain")
    chosen = neighbors(center, [center, *peers, other_cluster])
    assert [peer.sensor_id for peer in chosen] == ["p1", "p2", "p3", "p4", "p5"]


def test_without_coordinates_the_whole_cluster_is_used():
    lost = summary("lost", lat=None, lon=None)
    peers = [summary(f"p{i}", lat=36.79 + i) for i in range(1, 8)]
    assert len(neighbors(lost, [lost, *peers])) == 7


def test_spoofed_sensor_stands_out_from_its_neighbours():
    normal = [summary(f"p{i}", mean=0.5, last=0.5) for i in range(3)]
    spoofed = summary("spoofed", mean=0.8, last=0.9)
    features = spatial_features([spoofed, *normal])
    assert features["spoofed"]["spatial_delta_mean"] == pytest.approx(0.3)
    assert features["spoofed"]["spatial_delta_last"] == pytest.approx(0.4)
    assert features["spoofed"]["neighbor_count"] == 3


def test_lonely_sensor_gets_zeros():
    features = spatial_features([summary("alone")])
    assert features["alone"] == dict.fromkeys(SPATIAL_KEYS, 0.0)
