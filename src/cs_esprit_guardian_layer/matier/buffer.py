from collections import deque
from .sensor import Sensor
import time


WINDOW_SECONDS = 20
SLIDE_SECONDS = 10

class SensorBuffer:

    def __init__(
        self,
        sensor_id: str,
        sensor_type: str
    ):
        self.buffer_id = sensor_id
        self.sensor_id = sensor_id
        self.sensor_type = sensor_type

        
        self.events: deque[
            tuple[float, Sensor]
        ] = deque()

        self.next_flush_at: float | None = None

    def add(self, sensor: Sensor) -> None:

        arrival_time = time.monotonic()

        self.events.append(
            (
                arrival_time,
                sensor
            )
        )

        if self.next_flush_at is None:

            self.next_flush_at = (
                arrival_time
                + WINDOW_SECONDS
            )

    def should_flush(self) -> bool:

        if self.next_flush_at is None:
            return False

        return (
            time.monotonic()
            >= self.next_flush_at
        )

    def get_window(
        self
    ) -> list[Sensor]:

        return [
            sensor
            for _, sensor in self.events
        ]

    def slide(self) -> None:

        now = time.monotonic()

        
        cutoff = now - SLIDE_SECONDS

        while (
            self.events
            and self.events[0][0] < cutoff
        ):

            self.events.popleft()

        self.next_flush_at = (
            now + SLIDE_SECONDS
        )

    def __len__(self):

        return len(self.events)