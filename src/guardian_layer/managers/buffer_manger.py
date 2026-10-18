import queue
import threading
import time
from datetime import UTC, datetime
from uuid import uuid4

from guardian_layer.managers.interface.manager_interface import ManagerInterface
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import Ack, Buffer, Component, Sensor, Status

logger = get_logger(__name__)


class BufferManager(ManagerInterface):
    """Manage sensor reading buffers."""

    def __init__(self, flush_queue: queue.Queue[Buffer] | None = None) -> None:
        self.buffers: dict[str, Buffer] = {}
        self.flush_queue: queue.Queue[Buffer] = (
            flush_queue if flush_queue is not None else queue.Queue()
        )
        self._create_lock = threading.Lock()

    def validate(self, value: str) -> Ack:
        """Check whether a sensor buffer exists."""

        if value not in self.buffers:
            return Ack(
                id=str(uuid4()),
                detail=f"Buffer {value} not found",
                status=Status.FAILED,
                sender=Component.BUFFER,
                receiver=Component.CLUSTER,
            )

        return Ack(
            id=str(uuid4()),
            detail=f"Buffer {value} exists",
            status=Status.SUCCESS,
            sender=Component.BUFFER,
            receiver=Component.CLUSTER,
        )

    def create(self, sensor: Sensor) -> Buffer | None:
        """Create a buffer for a sensor if it does not already exist."""
        with self._create_lock:
            if self.validate(sensor.sensor_id).ok:
                return None

            now = datetime.now(UTC)
            buffer = Buffer(
                id=sensor.sensor_id,
                sensor_id=sensor.sensor_id,
                readings=[sensor],
                last_update=now,
            )
            self.buffers[sensor.sensor_id] = buffer
            return buffer

    def add(self, sensor: Sensor) -> Ack:
        """Add a sensor reading to its buffer, queueing any flushed Buffer."""

        buffer = self.buffers.get(sensor.sensor_id)
        if buffer is None:
            if self.create(sensor) is not None:
                return self._added(sensor)
            buffer = self.buffers[sensor.sensor_id]

        started = time.perf_counter_ns()
        try:
            flushed = buffer.add_reading(sensor)
        except Exception:
            # the reading is appended and add_reading put the flushed ones back
            logger.exception(
                "Buffer flush failed, readings kept",
                buffer_id=buffer.id,
                sensor_id=buffer.sensor_id,
            )
            return self._added(sensor)

        if flushed is not None:
            try:
                self.flush_queue.put_nowait(flushed)
            except queue.Full:
                buffer.restore(flushed.readings)
                logger.error(
                    "Flush queue full, readings restored",
                    buffer_id=buffer.id,
                    sensor_id=buffer.sensor_id,
                    restored=flushed.length,
                )
                return self._added(sensor)
            logger.info(
                "Buffer flushed",
                buffer_id=buffer.id,
                flushed_buffer_id=flushed.id,
                sensor_id=buffer.sensor_id,
                flushed=flushed.length,
                duration_us=(time.perf_counter_ns() - started) / 1000,
            )

        return self._added(sensor)

    def _added(self, sensor: Sensor) -> Ack:
        return Ack(
            id=str(uuid4()),
            detail=f"Sensor {sensor.sensor_id} added successfully",
            status=Status.SUCCESS,
            sender=Component.BUFFER,
            receiver=Component.CLUSTER,
        )

    def delete(self, id: str) -> Ack:
        """Delete one sensor buffer."""

        validation = self.validate(id)
        if not validation.ok:
            return validation

        del self.buffers[id]
        return Ack(
            id=str(uuid4()),
            detail=f"Buffer {id} deleted successfully",
            status=Status.SUCCESS,
            sender=Component.BUFFER,
            receiver=Component.CLUSTER,
        )

    def get(self, value: str) -> Buffer | Ack:
        """Return a sensor buffer or an acknowledgment if it does not exist."""

        validation = self.validate(value)
        if not validation.ok:
            return validation
        return self.buffers[value]
