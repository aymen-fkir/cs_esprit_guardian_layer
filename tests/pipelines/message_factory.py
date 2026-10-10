"""Build telemetry messages in the agreed schema for preprocessing tests."""

from typing import Any


def make_message(
    sensor_id: str = "water_level-01",
    value: float = 10.0,
    second: int = 0,
    *,
    packet_order: int | None = None,
    cluster_id: str | None = "water_level",
    lat: float | None = 36.79,
    lon: float | None = 10.18,
    lower_range: float | None = 0.0,
    upper_range: float | None = 100.0,
    with_metadata: bool = True,
) -> dict[str, Any]:
    """One message at 00:00:<second>Z; packet_order defaults to second + 1."""
    message: dict[str, Any] = {
        "sensor_id": sensor_id,
        "cluster_id": cluster_id,
        "value": value,
        "unit": "cm",
        "timestamp": f"2026-10-02T00:00:{second:02d}Z",
        "metadata": None,
    }
    if with_metadata:
        message["metadata"] = {
            "lat": lat,
            "lon": lon,
            "packet_order": second + 1 if packet_order is None else packet_order,
            "type": cluster_id,
            "upper_range": upper_range,
            "lower_range": lower_range,
        }
    return message
