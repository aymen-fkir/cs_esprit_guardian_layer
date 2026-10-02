from abc import ABC, abstractmethod

from ..matier.sensor import Sensor


class pre_processing(ABC):
    @abstractmethod
    def DataDeduplication(self, data: Sensor):
        pass

    @abstractmethod
    def SignalDecoupling(self, data: Sensor):
        pass

    @abstractmethod
    def FeatureEngineering(self, data: Sensor):
        pass
