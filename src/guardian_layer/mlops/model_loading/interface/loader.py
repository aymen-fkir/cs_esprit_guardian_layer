"""Model loader contract for the loader registry (PR #177 review)."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from guardian_layer.mlops.model_loading.schema import LoadedModel


class ModelLoader(ABC):
    """Loads one MLflow flavor; selected by flavor name via LoaderFactory."""

    @abstractmethod
    def load(self, model_dir: Path, flavor: Mapping[str, Any]) -> LoadedModel:
        """The model file, its sizes and a probability predictor.

        `flavor` is the flavor's block of the MLmodel file, with `data` and
        `model_format` already checked to be non-empty strings.
        """
