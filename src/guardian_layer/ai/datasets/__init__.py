"""Loaders that read the real sensor datasets (#69) into LabeledReading.

``DatasetLoader.caller`` picks one by name, so adding a source is one module, one
settings section and one ``case``.
"""

from collections.abc import Iterator

from guardian_layer.ai.datasets.array_of_things import ArrayOfThings
from guardian_layer.ai.datasets.beijing import Beijing
from guardian_layer.ai.datasets.bellinge import Bellinge
from guardian_layer.ai.datasets.chicago_beach import ChicagoBeach
from guardian_layer.ai.datasets.ett import Ett
from guardian_layer.ai.datasets.grid_frequency import GridFrequency
from guardian_layer.ai.datasets.intel_lab import IntelLab
from guardian_layer.ai.datasets.jena import Jena
from guardian_layer.ai.datasets.melbourne import Melbourne
from guardian_layer.ai.datasets.nab import Nab
from guardian_layer.ai.datasets.noaa import NoaaTides
from guardian_layer.ai.datasets.sensor_community import SensorCommunity
from guardian_layer.ai.datasets.traffic_speeds import TrafficSpeeds
from guardian_layer.ai.datasets.uci_air_quality import UciAirQuality
from guardian_layer.ai.datasets.uci_household import UciHousehold
from guardian_layer.ai.datasets.uci_load import UciLoad
from guardian_layer.ai.datasets.uk_flood import UkFlood
from guardian_layer.ai.datasets.uk_traffic import UkTraffic
from guardian_layer.ai.datasets.usgs import Usgs
from guardian_layer.utils.dataset_config import (
    DatasetSettings,
    get_dataset_settings,
)
from guardian_layer.utils.schema import LabeledReading

__all__ = [
    "ArrayOfThings",
    "Beijing",
    "Bellinge",
    "ChicagoBeach",
    "DatasetLoader",
    "Ett",
    "GridFrequency",
    "IntelLab",
    "Jena",
    "Melbourne",
    "Nab",
    "NoaaTides",
    "SensorCommunity",
    "TrafficSpeeds",
    "UciAirQuality",
    "UciHousehold",
    "UciLoad",
    "UkFlood",
    "UkTraffic",
    "Usgs",
]


class DatasetLoader:
    def __init__(self, settings: DatasetSettings | None = None) -> None:
        self.settings = settings or get_dataset_settings()

    def caller(self, source: str) -> Iterator[LabeledReading]:
        """The named source's readings; a plain method, so a bad name fails at once."""
        match source:
            case "intel_lab":
                return IntelLab(self.settings).load()
            case "nab":
                return Nab(self.settings).load()
            case "array_of_things":
                return ArrayOfThings(self.settings).load()
            case "traffic_speeds":
                return TrafficSpeeds(self.settings).load()
            case "uk_traffic":
                return UkTraffic(self.settings).load()
            case "uk_flood":
                return UkFlood(self.settings).load()
            case "usgs":
                return Usgs(self.settings).load()
            case "noaa_tides":
                return NoaaTides(self.settings).load()
            case "bellinge":
                return Bellinge(self.settings).load()
            case "chicago_beach":
                return ChicagoBeach(self.settings).load()
            case "grid_frequency":
                return GridFrequency(self.settings).load()
            case "ett":
                return Ett(self.settings).load()
            case "uci_air_quality":
                return UciAirQuality(self.settings).load()
            case "uci_load":
                return UciLoad(self.settings).load()
            case "uci_household":
                return UciHousehold(self.settings).load()
            case "beijing":
                return Beijing(self.settings).load()
            case "jena":
                return Jena(self.settings).load()
            case "sensor_community":
                return SensorCommunity(self.settings).load()
            case "melbourne":
                return Melbourne(self.settings).load()
            case _:
                raise ValueError(f"unknown dataset: {source}")
