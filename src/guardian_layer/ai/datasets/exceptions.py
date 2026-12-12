"""Exceptions raised by the dataset windowing and streaming pipeline (#186)."""


class NoEligibleWindows(ValueError):
    """Raised when a source has no clean sensor-window meeting min_samples."""
