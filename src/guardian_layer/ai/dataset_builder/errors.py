"""Typed errors for the dataset builder (#140)."""

from __future__ import annotations

from datetime import datetime, timedelta


class InsufficientDataError(ValueError):
    """Raised when available window coverage is below the configured minimum."""

    def __init__(
        self,
        *,
        horizon: str,
        required: timedelta,
        available: timedelta,
    ) -> None:
        self.horizon = horizon
        self.required = required
        self.available = available
        super().__init__(
            f"insufficient data for horizon={horizon!r}: "
            f"need {required}, have {available}"
        )


class MissingFeaturesError(ValueError):
    """Raised when a window is missing required feature keys."""

    def __init__(
        self, *, sensor_id: str, window_end: datetime, missing: list[str]
    ) -> None:
        self.sensor_id = sensor_id
        self.window_end = window_end
        self.missing = missing
        super().__init__(
            f"window of {sensor_id} ending {window_end.isoformat()} "
            f"missing required features: {missing}"
        )


class UploadVerificationError(RuntimeError):
    """Raised when an uploaded object is not visible in storage afterwards."""

    def __init__(self, *, path: str) -> None:
        self.path = path
        super().__init__(f"upload verification failed for {path}")


class ConcurrentBuildError(RuntimeError):
    """Raised when another build moved the cursor while this one was running."""

    def __init__(self, *, horizon: str) -> None:
        self.horizon = horizon
        super().__init__(
            f"another {horizon!r} build saved first; rerun to build the next batch"
        )


class UnsplittableDataError(ValueError):
    """Raised when no timestamp is left for test after train/val (#140)."""

    def __init__(self, *, rows: int) -> None:
        self.rows = rows
        super().__init__(
            f"cannot split {rows} rows: test needs a timestamp later than train/val"
        )


class EmptySplitError(ValueError):
    """Raised when the windows cannot fill every split yet (#194)."""

    def __init__(self, *, horizon: str, missing: list[str], timestamps: int) -> None:
        self.horizon = horizon
        self.missing = missing
        self.timestamps = timestamps
        super().__init__(
            f"cannot fill {missing} for horizon={horizon!r}: "
            f"only {timestamps} distinct window ends"
        )
