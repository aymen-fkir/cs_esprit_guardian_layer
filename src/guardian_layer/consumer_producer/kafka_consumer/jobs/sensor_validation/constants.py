"""Shared Flink state descriptors and constants for sensor-validation."""

from __future__ import annotations

from pyflink.common import Types
from pyflink.datastream.state import MapStateDescriptor

DEVICE_METADATA = MapStateDescriptor(
    "device_metadata",
    Types.STRING(),  # device_id
    Types.STRING(),  # JSON metadata
)
