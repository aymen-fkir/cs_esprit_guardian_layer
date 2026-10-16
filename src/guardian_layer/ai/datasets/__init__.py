"""Loaders that read the real sensor datasets (#69) into LabeledReading.

``DatasetLoader.caller`` picks one by name, so adding a source is one module, one
settings section and one ``case``.
"""

from collections.abc import Iterator

from guardian_layer.ai.datasets.array_of_things import ArrayOfThings
from guardian_layer.ai.datasets.intel_lab import IntelLab
from guardian_layer.ai.datasets.nab import Nab
from guardian_layer.utils.config import DatasetSettings, get_settings
from guardian_layer.utils.schema import LabeledReading

__all__ = ["ArrayOfThings", "DatasetLoader", "IntelLab", "Nab"]


class DatasetLoader:
    def __init__(self, settings: DatasetSettings | None = None) -> None:
        self.settings = settings or get_settings().datasets

    def caller(self, source: str) -> Iterator[LabeledReading]:
        """The named source's readings; a plain method, so a bad name fails at once."""
        match source:
            case "intel_lab":
                return IntelLab(self.settings).load()
            case "nab":
                return Nab(self.settings).load()
            case "array_of_things":
                return ArrayOfThings(self.settings).load()
            case _:
                raise ValueError(f"unknown dataset: {source}")
