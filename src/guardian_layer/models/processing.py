from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from guardian_layer.models.sensor import Anomalies

if TYPE_CHECKING:
    from guardian_layer.utils.config import KalmanSettings
    from guardian_layer.utils.dataset_config import FaultSettings, VisibilitySettings

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]
StrArray = npt.NDArray[np.str_]


class CheckResult(StrEnum):  # a static check that names no anomaly, instead of None
    PASS = "pass"  # checked, nothing wrong
    NOT_CHECKED = "not_checked"  # could not check (no range, bad input): not "clean"


@dataclass(frozen=True, slots=True)
class FaultContext:
    """What a fault function needs for the readings of one fault."""

    values: FloatArray
    rng: np.random.Generator
    settings: FaultSettings
    spread: float  # the sensor's normal within-window std
    sign: float  # drawn before the handler runs: +1 or -1
    value_range: tuple[float, float]
    elapsed: FloatArray  # per reading, the time since the fault began, in windows
    # per reading, grid-step position for fabricated sine/pattern; None = reading index
    steps: FloatArray | None = None


@dataclass(frozen=True, slots=True)
class VisibilityContext:
    """One sensor-window with and without its fault, for a visibility check (#186)."""

    before: FloatArray
    after: FloatArray
    spread: float  # the spread the fault was sized with
    settings: VisibilitySettings


@dataclass(frozen=True, slots=True)
class ScreenContext:
    """One sensor's readings in time order, for a screening test (#186)."""

    values: FloatArray
    starts: BoolArray  # the readings that follow missing ones, or no reading
    spread: float  # the sensor's normal spread, 0 when unknown
    period: float  # seconds between its readings


@dataclass(frozen=True, slots=True)
class CleanContext:
    """What a noise-cleaning function needs for one sensor's series (#66)."""

    values: FloatArray  # the raw readings, in time order
    kalman: KalmanSettings
    min_samples: int  # shorter series are returned unchanged


@dataclass(frozen=True, slots=True)
class KalmanPass:
    """The Kalman filter's forward pass over one series, per reading."""

    means: FloatArray  # the filtered level
    variances: FloatArray  # its variance after the update
    predicted: FloatArray  # its variance before the update (index 0 unused)
    jumps: BoolArray  # taken as they are, not smoothed


@dataclass(frozen=True)
class Verdict:  # what the anomaly model says about one sensor's window
    sensor_id: str
    score: float  # anomaly score, 1 - P(normal), 0-1
    label: Anomalies | None  # the anomaly the model names; None = normal

    @property
    def anomalous(self) -> bool:  # derived, cannot disagree with label
        return self.label is not None


@dataclass(frozen=True, slots=True)
class ModelMeta:
    """What an anomaly model's meta.json records beside its classifier file."""

    method: str
    threshold: float  # used when no rate threshold applies
    keys: tuple[str, ...]  # the feature columns, in the classifier's input order
    classes: tuple[Anomalies, ...]  # class i of the classifier is classes[i - 1]
    rate_thresholds: dict[float, float]  # readings per second -> threshold
    window_seconds: float | None  # the window the rates are counted in

    def threshold_for(
        self, sample_count: float, window_seconds: float | None = None
    ) -> float:
        """The threshold of a window with this many readings: the rate threshold
        nearest its readings per second, else the single threshold. A window
        length passed in replaces the saved one."""
        span = self.window_seconds if window_seconds is None else window_seconds
        if not self.rate_thresholds or not span or sample_count <= 0:
            return self.threshold
        rate = sample_count / span
        # rates are compared as ratios: 7.5/s is nearer 10/s than 1/s
        distance = {key: abs(math.log(rate / key)) for key in self.rate_thresholds}
        return self.rate_thresholds[min(distance, key=distance.__getitem__)]


@dataclass(frozen=True)
class SensorSummary:
    """What the spatial step needs from one sensor's normalized window."""

    sensor_id: str
    cluster: str
    lat: float | None
    lon: float | None
    mean: float
    last: float
