"""Types of model loading."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

# a loaded model's class probabilities for float32 feature rows
Predictor = Callable[[npt.NDArray[np.float32]], npt.NDArray[Any]]


@dataclass(frozen=True, slots=True)
class ModelFile:
    """The downloaded model file, its MLflow format and its input/output sizes."""

    path: Path
    model_format: str
    num_feature: int
    num_class: int


@dataclass(frozen=True, slots=True)
class LoadedModel:
    """What a model loader returns: the file and the probability predictor."""

    file: ModelFile
    predict: Predictor


@dataclass(frozen=True, slots=True)
class FlavorModel:
    """A loaded model and the MLflow flavor it was loaded through."""

    flavor: str
    model: LoadedModel
