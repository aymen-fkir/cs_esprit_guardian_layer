"""How a long table's window chunks become rows: one runner per table_runner name."""

from abc import ABC, abstractmethod

from guardian_layer.utils.schema import ChunkRows, WindowChunk


class TableRunner(ABC):
    @abstractmethod
    def run(self, chunks: list[WindowChunk]) -> list[ChunkRows]:
        """The rows of each chunk, in the chunks' order (a ChunkRunner)."""
