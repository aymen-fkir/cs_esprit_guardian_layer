from abc import abstractmethod
class static_check:
    @abstractmethod
    def sortByTime(self, data) :
        pass
    @abstractmethod
    def checkRange(self, data) :
        pass
    @abstractmethod
    def checkContinity(self, data) :
        pass
    @abstractmethod
    def validateVsSensor(self, data) :
        pass
