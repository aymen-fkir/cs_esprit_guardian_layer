"""Read fields from telemetry messages in the agreed schema (plain dicts).

All of ``metadata`` is optional and may be missing entirely, so every metadata read
goes through ``metadata_field``.
"""

from datetime import UTC, datetime
from typing import Any

Message = dict[str, Any]


def metadata_field(message: Message, key: str) -> Any:
    """Value of ``metadata[key]``, or None when metadata or the key is missing."""
    metadata = message.get("metadata") or {}
    return metadata.get(key)


def cluster_key(message: Message) -> str:
    """Group of the sensor: cluster_id, else metadata.type, else its own id."""
    cluster = message.get("cluster_id") or metadata_field(message, "type")
    return str(cluster or message["sensor_id"])


def timestamp_seconds(message: Message) -> float:
    """ISO 8601 timestamp as seconds since the epoch; no offset means UTC."""
    parsed = datetime.fromisoformat(message["timestamp"])
    if parsed.tzinfo is None:  # else Python reads it as the machine's local time
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.timestamp()
