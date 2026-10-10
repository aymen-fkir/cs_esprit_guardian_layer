from guardian_layer.managers.interface.manager_interface import ManagerInterface
from guardian_layer.utils.schema import Ack, Buffer


class BufferManager(ManagerInterface):
    """Manage all buffers."""

    def __init__(self) -> None:
        pass

    def add(self) -> Ack: ...

    def delete(self) -> Ack: ...

    def get(self, value: str) -> Buffer: ...
