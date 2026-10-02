import time
from collections import deque

from .sensor import Sensor


class SensorBuffer:
    WINDOW_SECONDS: int = 20
    SLIDE_SECONDS: int = 10
    # Initialize a buffer for one sensor.

    def __init__(self, sensor_id: str, sensor_type: str):
        self.buffer_id: str = sensor_id
        self.sensor_id: str = sensor_id
        self.sensor_type: str = sensor_type

        self.events: deque[tuple[float, Sensor]] = deque()

        self.next_flush_at: float | None = None

    # Add a sensor event to the buffer.
    def add(self, sensor: Sensor) -> None:

        arrival_time = time.monotonic()

        self.events.append((arrival_time, sensor))

        if self.next_flush_at is None:
            self.next_flush_at = arrival_time + self.WINDOW_SECONDS

    # Check whether the buffer has reached its next flush time.
    def should_flush(self) -> bool:

        if self.next_flush_at is None:
            return False

        return time.monotonic() >= self.next_flush_at

    # Return all sensor events currently stored in the buffer.
    def get_window(self) -> list[Sensor]:

        return [sensor for _, sensor in self.events]

    # Slide the buffer window by SLIDE_SECONDS(10 seconds)
    def slide(self) -> None:

        now = time.monotonic()

        cutoff = now - self.SLIDE_SECONDS

        while self.events and self.events[0][0] < cutoff:
            _ = self.events.popleft()

        self.next_flush_at = now + self.SLIDE_SECONDS

    # Return the number of events currently stored in the buffer.
    def __len__(self):

        return len(self.events)
