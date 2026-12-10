"""Environment variable parsing helpers for the static-check job."""

from __future__ import annotations

import os


def env_flag(name: str, *, default: bool) -> bool:
    """Parse a boolean environment variable with a default fallback."""
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes")
