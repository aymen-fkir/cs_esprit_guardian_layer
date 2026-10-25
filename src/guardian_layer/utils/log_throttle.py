"""Keep a failure that repeats from flooding the logs."""

import threading
import time


class LogThrottle:
    """At most one log line per (device, reason) per interval; counts the rest.

    The table is capped: once full, devices it has no room for share one line per
    reason, so a flood of spoofed device_ids cannot grow it without limit.
    """

    NO_DEVICE = ""  # failures that happen before a device_id is known
    OVERFLOW = "*"

    def __init__(
        self, interval_seconds: float = 30.0, max_entries: int = 10_000
    ) -> None:
        self._interval = interval_seconds
        self._max_entries = max_entries
        self._last: dict[tuple[str, str], tuple[float, int]] = {}
        self._pruned_at = float("-inf")
        self._lock = threading.Lock()

    def allow(self, device_id: str, reason: str) -> int | None:
        """Lines held back since the last one, or None to stay quiet."""
        now = time.monotonic()
        key = (device_id, reason)
        with self._lock:
            if key not in self._last and len(self._last) >= self._max_entries:
                self._prune(now)
                if len(self._last) >= self._max_entries:
                    key = (self.OVERFLOW, reason)
            last, suppressed = self._last.get(key, (float("-inf"), 0))
            if now - last < self._interval:
                self._last[key] = (last, suppressed + 1)
                return None
            self._last[key] = (now, 0)
            return suppressed

    def _prune(self, now: float) -> None:
        # at most once per interval, so a full table does not cost a scan per message
        if now - self._pruned_at < self._interval:
            return
        self._pruned_at = now
        # An expired entry would log again anyway; only its count is lost.
        self._last = {
            key: value
            for key, value in self._last.items()
            if now - value[0] < self._interval
        }
