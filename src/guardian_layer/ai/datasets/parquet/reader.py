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


def pop_float_column(frame: pl.DataFrame, name: str) -> np.ndarray:
    """Pop a float column with null as NaN, as collect stores none."""
    series = frame.drop_in_place(name)
    if series.null_count():
        series = series.fill_null(float("nan"))
    return series.to_numpy().astype(np.float64, copy=False)


def pop_str_column(frame: pl.DataFrame, name: str) -> np.ndarray:
    """Pop a string column as a numpy unicode array."""
    return np.array(frame.drop_in_place(name).to_list(), dtype=np.str_)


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

    def sampled_scan(self, folder: Path, source: str) -> pl.LazyFrame:
        """The query for the sampled rows in file order, before skipping or capping."""
        every_hours, block_hours = current_pair(self.settings, source)
        lazy = scan_parts(folder)
        if every_hours > 1:
            lazy = lazy.filter(block_filter([(every_hours, block_hours)]))
        return lazy

    def scan(self, folder: Path, source: str) -> pl.LazyFrame:
        """The query for the sampled rows in file order, one past max_readings."""
        injection = self.settings.injection
        lazy = self.sampled_scan(folder, source)
        if (pattern := injection.skipped_types.get(source)) is not None:
            lazy = lazy.filter(~pl.col("type").str.contains(pattern))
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
        pattern = injection.skipped_types.get(source)
        frame = self.scan(folder, source).collect()
        if frame.height > injection.max_readings:  # collect's safety net
            logger.warning(
                "Stopped reading at max_readings",
                source=source,
                max_readings=injection.max_readings,
            )
            frame = frame.head(injection.max_readings)
        if frame.height == 0:
            if (
                pattern is not None
                and self.sampled_scan(folder, source)
                .head(1)
                .select(pl.lit(1))
                .collect()
                .height
                > 0
            ):
                raise ValueError(
                    f"{source}: no reading left after skipping the types {pattern}"
                )
            raise ValueError(
                f"{source}: no reading (empty source, or none in the sampled hours)"
            )
        if pattern is not None:
            skipped_sensors, skipped_readings = (
                self.sampled_scan(folder, source)
                .filter(pl.col("type").str.contains(pattern))
                .select(sensors=pl.col("sensor_id").n_unique(), readings=pl.len())
                .collect()
                .row(0)
            )
            if skipped_sensors > 0:
                logger.info(
                    "Skipped sensor types",
                    source=source,
                    sensors=int(skipped_sensors),
                    readings=int(skipped_readings),
                )
        return frame

    def columns(self, frame: pl.DataFrame) -> RawReadings:
        """The rows as collect's columns: sensors indexed in first-seen order."""
        # the first reading of each sensor gives its per-sensor values, as in collect
        per_sensor = frame.select(
            "sensor_id", "cluster_id", "unit", "type", "lower_range", "upper_range"
        ).unique(subset=["sensor_id"], keep="first", maintain_order=True)
        for name in ("cluster_id", "unit", "type", "lower_range", "upper_range"):
            frame.drop_in_place(name)
        ids = per_sensor["sensor_id"]
        sensor = (
            frame.drop_in_place("sensor_id")
            .replace_strict(ids.to_list(), list(range(len(ids))), return_dtype=pl.Int64)
            .to_numpy()
            .astype(np.int64, copy=False)
        )
        label_index = {label.value: index for index, label in enumerate(Anomalies)}
        label = (
            frame.drop_in_place("label")
            .replace_strict(label_index, return_dtype=pl.Int8)
            .fill_null(-1)
            .to_numpy()
            .astype(np.int8, copy=False)
        )
        return RawReadings(
            time=pop_float_column(frame, "timestamp"),
            value=pop_float_column(frame, "value"),
            lat=pop_float_column(frame, "lat"),
            lon=pop_float_column(frame, "lon"),
            sensor=sensor,
            packet_order=frame.drop_in_place("packet_order")
            .to_numpy()
            .astype(np.int64, copy=False),
            label=label,
            event=frame.drop_in_place("event").to_numpy().astype(np.bool_, copy=False),
            sensor_id=pop_str_column(per_sensor, "sensor_id"),
            cluster_id=pop_str_column(per_sensor, "cluster_id"),
            unit=pop_str_column(per_sensor, "unit"),
            sensor_type=pop_str_column(per_sensor, "type"),
            lower_range=pop_float_column(per_sensor, "lower_range"),
            upper_range=pop_float_column(per_sensor, "upper_range"),
        )
