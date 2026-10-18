import threading
import time
from collections import OrderedDict
from datetime import UTC, datetime
from uuid import uuid4

from guardian_layer.managers.interface.manager_interface import ManagerInterface
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import (
    Ack,
    Anomalies,
    Buffer,
    Component,
    Sensor,
    Status,
)
from guardian_layer.utils.sensor_verification import verify_sensor

logger = get_logger(__name__)
_REJECTION_LOG_INTERVAL = 60.0
_REJECTION_CACHE_SIZE = 4096
_rejection_logs: OrderedDict[str, tuple[float, int]] = OrderedDict()
_rejection_logs_lock = threading.Lock()


class BufferManager(ManagerInterface):
    """Manage sensor reading buffers."""

    def __init__(self) -> None:
        self.buffers: dict[str, Buffer] = {}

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

        result = verify_sensor(sensor)
        if not result.valid:
            _log_rejection(sensor, "; ".join(result.errors))
            return None
        _apply_anomaly_flags(sensor, result.anomalies)

        if self.validate(sensor.sensor_id).ok:
            return None

        return self._create(sensor)

    def _create(self, sensor: Sensor) -> Buffer:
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
        """Add a sensor reading to its buffer."""

        result = verify_sensor(sensor)
        if not result.valid:
            reason = "; ".join(result.errors)
            _log_rejection(sensor, reason)
            return Ack(
                id=str(uuid4()),
                detail=f"Sensor {sensor.sensor_id} rejected: {reason}",
                status=Status.FAILED,
                sender=Component.BUFFER,
                receiver=Component.CLUSTER,
            )
        _apply_anomaly_flags(sensor, result.anomalies)

        validation = self.validate(sensor.sensor_id)
        if not validation.ok:
            self._create(sensor)
        else:
            buffer = self.buffers[sensor.sensor_id]
            buffer.readings.append(sensor)
            buffer.last_update = datetime.now(UTC)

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


def _apply_anomaly_flags(sensor: Sensor, anomalies: tuple[Anomalies, ...]) -> None:
    sensor.quality_flags = list(dict.fromkeys((*sensor.quality_flags, *anomalies)))


def _log_rejection(sensor: Sensor, reason: str) -> None:
    now = time.monotonic()
    with _rejection_logs_lock:
        previous = _rejection_logs.get(sensor.sensor_id)
        if previous is not None and now - previous[0] < _REJECTION_LOG_INTERVAL:
            _rejection_logs[sensor.sensor_id] = (previous[0], previous[1] + 1)
            _rejection_logs.move_to_end(sensor.sensor_id)
            return

        suppressed = previous[1] if previous is not None else 0
        _rejection_logs[sensor.sensor_id] = (now, 0)
        _rejection_logs.move_to_end(sensor.sensor_id)
        while len(_rejection_logs) > _REJECTION_CACHE_SIZE:
            _rejection_logs.popitem(last=False)

    sensor_type = sensor.metadata.type if sensor.metadata is not None else "unknown"
    logger.warning(
        "Rejected sensor reading: sensor_id=%s type=%s reason=%s",
        sensor.sensor_id,
        sensor_type,
        reason,
        sensor_id=sensor.sensor_id,
        sensor_type=sensor_type,
        reason=reason,
        suppressed_since_last_log=suppressed,
    )
