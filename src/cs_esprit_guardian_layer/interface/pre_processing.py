from abc import abstractmethod
class pre_processing:
    @abstractmethod
    def DataDeduplication(self, data) :
        pass
    @abstractmethod
    def SignalDecoupling(self, data) :
        pass
    @abstractmethod
    def FeatureEngineering(self, data) :
        pass
   