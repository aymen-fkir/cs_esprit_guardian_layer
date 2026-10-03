from __future__ import annotations

import time
from collections import deque
from concurrent.futures import Executor, ThreadPoolExecutor
from threading import Lock
from typing import TYPE_CHECKING

from .sensor import Sensor
from .SensorPreProcessing import SensorPreProcessing

if TYPE_CHECKING:
    from .SensorStaticCheck import SensorStaticCheck


class SensorBuffer:
    """Store telemetry for one sensor using a sliding time window."""

    WINDOW_SECONDS = 20
    SLIDE_SECONDS = 10

    def __init__(
        self,
        sensor_id: str,
        sensor_type: str,
        static_check: SensorStaticCheck,
        preprocessing: SensorPreProcessing,
        executor: Executor | None = None,
    ):
        self.buffer_id = sensor_id
        self.sensor_id = sensor_id
        self.sensor_type = sensor_type

        self.static_check = static_check
        self.preprocessing = preprocessing

        self.events: deque[tuple[float, Sensor]] = deque()
        self.next_flush_at: float | None = None

        self.lock = Lock()
        self.executor = executor or ThreadPoolExecutor(max_workers=2)

    def add(self, sensor: Sensor) -> bool:
        """Add a sensor reading to the buffer."""
        # ---------------------------
        # 1. STATIC VALIDATION
        # ---------------------------

        self.static_check.checkRange(sensor)
        self.static_check.validateVsSensor(sensor)

        # ---------------------------
        # 2. ADD VALID SENSOR
        # ---------------------------

        arrival_time = time.monotonic()

        with self.lock:
            self.events.append((arrival_time, sensor))

            if self.next_flush_at is None:
                self.next_flush_at = arrival_time + self.WINDOW_SECONDS

        return True

    def should_flush(self) -> bool:
        """Return whether the next sliding window is ready."""
        now = time.monotonic()

        with self.lock:
            return self.next_flush_at is not None and now >= self.next_flush_at

    def get_window(self) -> list[Sensor]:
        """Return a snapshot of the current buffer."""
        with self.lock:
            return [sensor for _, sensor in self.events]

    def flush(self) -> None:
        """Process the current window and retain the latest 10 seconds."""
        now = time.monotonic()

        with self.lock:
            if not self.events:
                return

            window = [sensor for _, sensor in self.events]
            cutoff = now - self.SLIDE_SECONDS

            while self.events and self.events[0][0] < cutoff:
                self.events.popleft()

            self.next_flush_at = now + self.SLIDE_SECONDS

        # Slow work happens after releasing the lock.
        self.executor.submit(
            self._process_window,
            window,
        )

    def _process_window(
        self,
        window: list[Sensor],
    ) -> None:
        """Process one completed telemetry window."""
        # Database insert
        # anomaly detection
        # encryption
        # Kafka publishing
        # Sort measurements by sensor timestamp
        sorted_window = self.static_check.sortByTime(window)

        # Check missing measurements
        self.static_check.checkContinuity(sorted_window)

        print(f"Processing {len(sorted_window)} events")

    def __len__(self) -> int:
        with self.lock:
            return len(self.events)

    def get_latest(self) -> Sensor | None:
        with self.lock:
            if not self.events:
                return None

            return self.events[-1][1]
