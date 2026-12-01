"""Typed errors for the dataset builder (#140)."""

from __future__ import annotations

from datetime import timedelta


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

    def __init__(self, *, window_id: int, missing: list[str]) -> None:
        self.window_id = window_id
        self.missing = missing
        super().__init__(f"window id={window_id} missing required features: {missing}")


class UploadVerificationError(RuntimeError):
    """Raised when an uploaded object is not visible in storage afterwards."""

    def __init__(self, *, path: str) -> None:
        self.path = path
        super().__init__(f"upload verification failed for {path}")


class UnsplittableDataError(ValueError):
    """Raised when no timestamp is left for test after train/val (#140)."""

    def __init__(self, *, rows: int) -> None:
        self.rows = rows
        super().__init__(
            f"cannot split {rows} rows: test needs a timestamp later than train/val"
        )
