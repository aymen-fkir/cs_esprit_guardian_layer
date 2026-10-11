# create manger interface for all managers to implement

from abc import ABC, abstractmethod

from guardian_layer.utils.schema import Ack, Buffer, Cluster


class ManagerInterface(ABC):
    @abstractmethod
    def add(self) -> Ack: ...
    @abstractmethod
    def delete(self) -> Ack: ...
    @abstractmethod
    def validate(self, value: str) -> Ack: ...
    @abstractmethod
    def get(self, value: str) -> Buffer | Cluster | None: ...
