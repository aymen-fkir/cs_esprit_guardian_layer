"""Errors of the array table build."""


class UntrustedChunk(RuntimeError):
    """A chunk not read from the validated cache: the array runner skips the
    per-reading validator, so it refuses one. Not a ValueError: long_part skips a
    source on ValueError, and this is a caller's bug, not a source without data."""


class UnknownRunner(KeyError):
    """A table_runner name with no runner in the registry."""
