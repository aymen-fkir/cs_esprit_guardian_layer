"""Data schemas for the model-inference PyFlink job."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .constants import Float32Array


@dataclass(frozen=True, slots=True)
class FeatureBatch:
    """One 20 s window's fast-sensor feature matrix and metadata ready for Triton."""

    sensor_ids: tuple[str, ...]
    sample_counts: tuple[float, ...]
    sensor_metadata: tuple[dict[str, Any], ...]
    matrix: Float32Array
    skipped_slow: int
