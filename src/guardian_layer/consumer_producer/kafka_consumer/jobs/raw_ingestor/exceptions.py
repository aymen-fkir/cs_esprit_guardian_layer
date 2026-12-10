"""Exceptions raised by the InfluxDB raw-telemetry ingestor."""

from __future__ import annotations

from .constants import (
    ERROR_CODE_INFLUX_WRITE,
    SIGNAL_INFLUX_WRITE_ERROR,
)


class InfluxWriteError(RuntimeError):
    """Raised when an InfluxDB batch write fails with a classified signal."""

    def __init__(
        self,
        reason: str,
        *,
        signal: str = SIGNAL_INFLUX_WRITE_ERROR,
        error_code: str = ERROR_CODE_INFLUX_WRITE,
    ) -> None:
        super().__init__(reason)
        self.signal = signal
        self.reason = reason
        self.error_code = error_code
