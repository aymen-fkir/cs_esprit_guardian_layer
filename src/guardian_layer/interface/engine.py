from abc import ABC, abstractmethod

from ..matier.sensor import Sensor


class Engine(ABC):
    @abstractmethod
    def predict(self, data: Sensor):
        pass
