from abc import ABC, abstractmethod

from ..matier.sensor import Sensor


class static_check(ABC):
    @abstractmethod
    def sortByTime(self, data: Sensor):
        pass
    @abstractmethod
    def checkRange(self, data: Sensor):
        pass
    @abstractmethod
    def checkContinity(self, data: Sensor):
        pass
    @abstractmethod
    def validateVsSensor(self, data: Sensor):
        pass
