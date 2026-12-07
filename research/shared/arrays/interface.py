"""How a table's window chunks become rows: one runner per table_runner name, and
one set of columns per table (the long or the short rows)."""

from abc import ABC, abstractmethod

from guardian_layer.utils.schema import ChunkRows, FloatArray, WindowChunk
from research.shared.arrays.schema import SensorColumns, SensorWindow, WindowSeries


class TableRunner(ABC):
    @abstractmethod
    def run(self, chunks: list[WindowChunk]) -> list[ChunkRows]:
        """The rows of each chunk, in the chunks' order (a ChunkRunner)."""


class TableColumns(ABC):
    """What the array runners build per window of a table (#169)."""

    @abstractmethod
    def times(self, chunk: WindowChunk) -> FloatArray:
        """Each reading's epoch seconds, as the table's process sees them."""

    @abstractmethod
    def series(
        self, chunk: WindowChunk, rows: slice, times: FloatArray
    ) -> WindowSeries:
        """The window's per-sensor series."""

    @abstractmethod
    def row_sensors(self, series: WindowSeries) -> list[SensorWindow]:
        """The series that get a row, in the order sensor_columns gives them."""

    @abstractmethod
    def sensor_columns(
        self, series: WindowSeries, chunk: WindowChunk
    ) -> list[SensorColumns]:
        """Each row sensor's columns but the ones that read the whole window."""

    @abstractmethod
    def window_rows(
        self, columns: list[SensorColumns], series: WindowSeries, chunk: WindowChunk
    ) -> list[tuple[int, list[float]]]:
        """The window's (group, row) pairs in the process's order."""
