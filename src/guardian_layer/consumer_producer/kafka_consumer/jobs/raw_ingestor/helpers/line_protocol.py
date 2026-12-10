"""InfluxDB line-protocol conversion and deterministic sharding helpers."""

from __future__ import annotations

import zlib

from influxdb_client.client.write.point import Point
from influxdb_client.domain.write_precision import WritePrecision

from guardian_layer.models.sensor import Sensor


def reading_to_point(sensor: Sensor) -> Point:
    """Map a validated ``Sensor`` deterministically to an InfluxDB ``Point``."""
    point = (
        Point("sensor_reading")
        .tag("sensor_id", sensor.sensor_id)
        .tag("cluster_id", sensor.cluster_id)
        .field("value", float(sensor.value))
        .field("unit", sensor.unit)
        .time(sensor.timestamp, WritePrecision.US)
    )
    if sensor.reading_id:
        point.tag("reading_id", sensor.reading_id)
    if sensor.status is not None:
        point.field("status", sensor.status)
    if sensor.quality_flags:
        point.field(
            "quality_flags",
            ",".join(flag.value for flag in sensor.quality_flags),
        )
    if sensor.metadata is not None:
        point.tag("sensor_type", sensor.metadata.type)
        if sensor.metadata.zone_id:
            point.tag("zone_id", sensor.metadata.zone_id)
        point.field("packet_order", sensor.metadata.packet_order)
        if sensor.metadata.lat is not None:
            point.field("lat", float(sensor.metadata.lat))
        if sensor.metadata.lon is not None:
            point.field("lon", float(sensor.metadata.lon))
        if sensor.metadata.lower_range is not None:
            point.field("lower_range", float(sensor.metadata.lower_range))
        if sensor.metadata.upper_range is not None:
            point.field("upper_range", float(sensor.metadata.upper_range))
    return point


def shard_for_line(line: str, num_shards: int) -> str:
    """Deterministic shard key derived from ``sensor_id`` tag (or full line)."""
    marker = "sensor_id="
    start = line.find(marker)
    if start != -1:
        val_start = start + len(marker)
        end = len(line)
        for sep in (",", " "):
            idx = line.find(sep, val_start)
            if idx != -1 and idx < end:
                end = idx
        key = line[val_start:end]
    else:
        key = line
    return str(zlib.crc32(key.encode("utf-8")) % max(1, num_shards))
