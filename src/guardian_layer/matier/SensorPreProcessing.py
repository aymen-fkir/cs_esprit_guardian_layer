from ..interface.pre_processing import PreProcessing
from .sensor import Sensor


class SensorPreProcessing(PreProcessing):
    def DataDeduplication(self, data: Sensor) -> Sensor | None:
        # Add duplicate detection later
        return data

    def SignalDecoupling(self, data: Sensor) -> Sensor:
        # Transform signal if necessary
        return data

    def FeatureEngineering(self, data: Sensor) -> Sensor:
        # Add/calculates features if necessary
        return data
