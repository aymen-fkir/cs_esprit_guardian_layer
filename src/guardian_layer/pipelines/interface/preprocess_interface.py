from abc import ABC, abstractmethod

from guardian_layer.utils.schema import Sensor


class PreProcessing(ABC):
    @abstractmethod
    def DataDeduplication(self, data: Sensor) -> Sensor | None:
        pass

    @abstractmethod
    def SignalDecoupling(self, data: Sensor) -> Sensor | None:
        pass

    @abstractmethod
    def FeatureEngineering(self, data: Sensor) -> Sensor | None:
        pass
