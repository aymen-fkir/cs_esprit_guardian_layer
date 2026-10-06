from abc import ABC, abstractmethod

from ..matier.sensor import Sensor


class StaticCheck(ABC):
    @abstractmethod
    def sortByTime(self, data: list[Sensor]) -> list[Sensor]:
        pass

    @abstractmethod
    def checkRange(self, data: Sensor) -> bool:
        pass

    @abstractmethod
    def checkContinuity(self, data: list[Sensor]) -> bool:
        pass

    @abstractmethod
    def validateVsSensor(self, data: Sensor) -> bool:
        pass
