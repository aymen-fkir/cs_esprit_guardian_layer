"""Keyed broadcast operator attaching device metadata to sensor events."""

from __future__ import annotations

import json
from collections.abc import Iterator

from pyflink.datastream.functions import KeyedBroadcastProcessFunction

from ..constants import DEVICE_METADATA


class DeviceEnrichment(KeyedBroadcastProcessFunction):
    """Join keyed sensor events with broadcast device metadata state."""

    def process_broadcast_element(self, value, ctx) -> None:
        """Receive metadata updates and update the broadcast state."""
        try:
            metadata = json.loads(value)
            device_id = metadata["device_id"]
        except (json.JSONDecodeError, KeyError, TypeError):
            # A bad record on the metadata topic must not kill the job.
            return

        state = ctx.get_broadcast_state(DEVICE_METADATA)

        if metadata.get("operation") == "delete":
            state.remove(device_id)
            return

        state.put(device_id, value)

    def process_element(self, value, ctx) -> Iterator[str]:  # type: ignore[override]
        """Attach broadcast metadata (if any) under 'device_metadata'."""
        event = json.loads(value)  # validated by ParseJson
        device_id = event["device_id"]

        state = ctx.get_broadcast_state(DEVICE_METADATA)
        metadata = state.get(device_id)

        if metadata is None:
            # Metadata not available yet: pass the event through unenriched.
            yield value
            return

        yield json.dumps({**event, "device_metadata": json.loads(metadata)})
