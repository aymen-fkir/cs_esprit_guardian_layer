"""Read a source of a Parquet copy into the RawReadings collect builds (#158).

Same rows, same sensor order, same values as a raw read with the same settings:
the sampled blocks are filtered in polars, ``max_readings`` stops after the filter,
and the pre-sampled sources get their packet_order recounted over the sampled rows,
as their loaders count it.
"""

from collections.abc import Sequence
from functools import reduce
from operator import or_
from pathlib import Path

import numpy as np
import polars as pl

from guardian_layer.ai.datasets.parquet.exceptions import (
    ParquetCopyIncomplete,
    ParquetSettingsMismatch,
    ParquetSourceMissing,
)
from guardian_layer.ai.datasets.parquet.manifest import (
    current_pair,
    mismatch,
    read_manifest,
)
from guardian_layer.models import RawReadings
from guardian_layer.utils.dataset_config import DatasetSettings
from guardian_layer.utils.helpers import find_project_root
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import Anomalies

logger = get_logger(__name__)


def project_path(path: str | Path) -> Path:
    """The path, a relative one under the project root, as datasets.root."""
    # an absolute path replaces the project root (pathlib's join rule)
    return (find_project_root() or Path.cwd()) / path


def parquet_root(settings: DatasetSettings) -> Path:
    """The Parquet copy's folder, datasets.root."""
    return project_path(settings.root)


def scan_parts(folder: Path) -> pl.LazyFrame:
    """The folder's parts in file order, listed by pathlib: polars would read
    ``[`` or ``*`` in the folder's own path as a glob."""
    parts = sorted(folder.glob("*.parquet"))
    if not parts:
        raise ParquetSourceMissing(f"no Parquet part in {folder}; export it again")
    return pl.scan_parquet(parts, glob=False)


def block_filter(pairs: Sequence[tuple[int, int]]) -> pl.Expr:
    """True for a reading in a sampled block of any (every_hours, block_hours) pair:
    common.in_sampled_block in polars."""
    hour = pl.col("timestamp") // 3600
    blocks = [hour % every < block for every, block in pairs]
    return reduce(or_, blocks) if blocks else pl.lit(True)


def float_column(frame: pl.DataFrame, name: str) -> np.ndarray:
    """A float column with null as NaN, as collect stores none."""
    return frame[name].fill_null(float("nan")).to_numpy().astype(np.float64)


def str_column(frame: pl.DataFrame, name: str) -> np.ndarray:
    return np.array(frame[name].to_list(), dtype=np.str_)


class ParquetReadings:
    def __init__(self, settings: DatasetSettings) -> None:
        self.settings = settings

    def raw(self, source: str) -> RawReadings:
        """The source's sampled readings; raises when the copy cannot give them as
        these settings ask."""
        folder = parquet_root(self.settings)
        entry = read_manifest(folder).sources.get(source)
        if entry is None:
            raise ParquetSourceMissing(
                f"{source}: not in the Parquet copy at {folder}; export it first"
            )
        message = mismatch(entry, source, self.settings)
        if message is not None:
            raise ParquetSettingsMismatch(message)
        parts = folder / source
        if not parts.is_dir():
            raise ParquetSourceMissing(
                f"{source}: the manifest lists it but {parts} is missing; export it"
            )
        # from the part footers only: a lost or extra part would change the dataset
        rows = scan_parts(parts).select(pl.len()).collect().item()
        if rows != entry.rows:
            raise ParquetCopyIncomplete(
                f"{source}: the manifest lists {entry.rows} rows but {parts} holds "
                f"{rows}; export or copy the source again"
            )
        return self.columns(self.frame(parts, source))

    def scan(self, folder: Path, source: str) -> pl.LazyFrame:
        """The query for the sampled rows in file order, one past max_readings."""
        injection = self.settings.injection
        every_hours, block_hours = current_pair(self.settings, source)
        lazy = scan_parts(folder)
        if every_hours > 1:
            lazy = lazy.filter(block_filter([(every_hours, block_hours)]))
        # the cap first: a window function blocks the limit, so recounting first
        # would read every filtered row; a row's recount needs only earlier rows
        lazy = lazy.head(injection.max_readings + 1)
        if source in self.settings.parquet.presampled:
            # the loader counts packet_order over the sampled raw lines only
            lazy = lazy.with_columns(
                packet_order=pl.int_range(1, pl.len() + 1, dtype=pl.Int64).over(
                    "sensor_id"
                )
            )
        return lazy

    def frame(self, folder: Path, source: str) -> pl.DataFrame:
        """The sampled rows in file order, at most max_readings of them."""
        injection = self.settings.injection
        frame = self.scan(folder, source).collect()
        if frame.height > injection.max_readings:  # collect's safety net
            logger.warning(
                "Stopped reading at max_readings",
                source=source,
                max_readings=injection.max_readings,
            )
            frame = frame.head(injection.max_readings)
        if frame.height == 0:
            raise ValueError(
                f"{source}: no reading (empty source, or none in the sampled hours)"
            )
        return frame

    def columns(self, frame: pl.DataFrame) -> RawReadings:
        """The rows as collect's columns: sensors indexed in first-seen order."""
        ids = frame["sensor_id"].unique(maintain_order=True)
        sensor = frame["sensor_id"].replace_strict(
            ids.to_list(), list(range(len(ids))), return_dtype=pl.Int64
        )
        # the first reading of each sensor gives its per-sensor values, as in collect
        per_sensor = frame.group_by("sensor_id", maintain_order=True).first()
        label_index = {label.value: index for index, label in enumerate(Anomalies)}
        label = (
            frame["label"]
            .replace_strict(label_index, return_dtype=pl.Int8)
            .fill_null(-1)
        )
        return RawReadings(
            time=float_column(frame, "timestamp"),
            value=float_column(frame, "value"),
            lat=float_column(frame, "lat"),
            lon=float_column(frame, "lon"),
            sensor=sensor.to_numpy().astype(np.int64),
            packet_order=frame["packet_order"].to_numpy().astype(np.int64),
            label=label.to_numpy().astype(np.int8),
            event=frame["event"].to_numpy().astype(np.bool_),
            sensor_id=np.array(ids.to_list(), dtype=np.str_),
            cluster_id=str_column(per_sensor, "cluster_id"),
            unit=str_column(per_sensor, "unit"),
            sensor_type=str_column(per_sensor, "type"),
            lower_range=float_column(per_sensor, "lower_range"),
            upper_range=float_column(per_sensor, "upper_range"),
        )
