"""Export the loaders' readings to Parquet, one folder of parts per source (#158).

The loaders run as they are, with their raw-line pre-sampling off, so a copy holds
every reading and the same cleaning (skipped sensors, chosen columns) as a raw read.
This runs at the loaders' Python speed: a one-time cost of hours for Array of Things.
"""

import shutil
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path

import polars as pl

from guardian_layer.ai.dataset_factory import DatasetFactory
from guardian_layer.ai.datasets.parquet.exceptions import ParquetManifestMissing
from guardian_layer.ai.datasets.parquet.manifest import (
    loader_settings,
    read_manifest,
    write_manifest,
)
from guardian_layer.models import PARQUET_SCHEMA, ParquetManifest, SourceEntry
from guardian_layer.utils.dataset_config import DatasetSettings
from guardian_layer.utils.logger import get_logger
from guardian_layer.utils.schema import LabeledReading

logger = get_logger(__name__)

type Load = Callable[[str, DatasetSettings], Iterable[LabeledReading]]


def factory_load(name: str, settings: DatasetSettings) -> Iterator[LabeledReading]:
    """The registered loader's readings."""
    return DatasetFactory(settings).load(name)


def unsampled(settings: DatasetSettings) -> DatasetSettings:
    """The settings with no source sampled, so the loaders read every raw line."""
    injection = settings.injection.model_copy(update={"sample_every_hours": {}})
    return settings.model_copy(update={"injection": injection})


def reading_frames(
    readings: Iterable[LabeledReading], chunk_rows: int
) -> Iterator[pl.DataFrame]:
    """The readings as frames of at most ``chunk_rows`` rows, in loader order."""
    columns: dict[str, list[object]] = {name: [] for name in PARQUET_SCHEMA}
    for reading in readings:
        sensor, meta = reading.sensor, reading.sensor.metadata
        if meta is None:  # as collect: packet_order and type live there
            raise ValueError(f"reading without metadata: {sensor.sensor_id}")
        columns["timestamp"].append(sensor.timestamp.timestamp())
        columns["value"].append(sensor.value)
        columns["sensor_id"].append(sensor.sensor_id)
        columns["cluster_id"].append(sensor.cluster_id)
        columns["unit"].append(sensor.unit)
        columns["type"].append(meta.type)
        columns["lower_range"].append(meta.lower_range)
        columns["upper_range"].append(meta.upper_range)
        columns["lat"].append(meta.lat)
        columns["lon"].append(meta.lon)
        columns["packet_order"].append(meta.packet_order)
        columns["label"].append(None if reading.label is None else reading.label.value)
        columns["event"].append(reading.event)
        if len(columns["timestamp"]) == chunk_rows:
            yield pl.DataFrame(columns, schema=PARQUET_SCHEMA)
            columns = {name: [] for name in PARQUET_SCHEMA}
    if columns["timestamp"]:
        yield pl.DataFrame(columns, schema=PARQUET_SCHEMA)


class ParquetExporter:
    def __init__(self, settings: DatasetSettings, load: Load = factory_load) -> None:
        self.settings = settings
        self.load = load

    def export(self, names: Sequence[str], out: Path) -> ParquetManifest:
        """Exports each source into ``out``, keeping the other sources of an earlier
        export; the manifest is rewritten after each source, so a stopped run keeps
        the sources it finished."""
        try:
            manifest = read_manifest(out)
        except ParquetManifestMissing:
            manifest = ParquetManifest()
        for name in names:
            manifest.sources[name] = self.export_source(name, out)
            write_manifest(out, manifest)
        return manifest

    def export_source(self, name: str, out: Path) -> SourceEntry:
        """Writes the source's parts to ``out/<name>.part``, then moves the folder
        to ``out/<name>``: an interrupted export leaves no source to read."""
        partial = out / f"{name}.part"
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        try:
            entry = self.write_parts(name, partial)
        except BaseException:  # Ctrl-C on an hours-long export too: no half source
            shutil.rmtree(partial, ignore_errors=True)
            raise
        final = out / name
        shutil.rmtree(final, ignore_errors=True)
        partial.rename(final)
        logger.info("Exported source", source=name, rows=entry.rows, path=str(final))
        return entry

    def write_parts(self, name: str, folder: Path) -> SourceEntry:
        """The source's readings as zstd parts in ``folder``, and its entry."""
        readings = self.load(name, unsampled(self.settings))
        rows, sensors, size = 0, set[str](), 0
        start, end = float("inf"), float("-inf")
        frames = reading_frames(readings, self.settings.parquet.chunk_rows)
        for number, frame in enumerate(frames):
            path = folder / f"part-{number:05d}.parquet"
            frame.write_parquet(path, compression="zstd", statistics=True)
            rows += frame.height
            sensors.update(frame["sensor_id"].unique().to_list())
            start = min(start, frame["timestamp"].min())  # pyright: ignore[reportArgumentType]
            end = max(end, frame["timestamp"].max())  # pyright: ignore[reportArgumentType]
            size += path.stat().st_size
            logger.info("Wrote Parquet part", source=name, part=number, rows=rows)
        if not rows:
            raise ValueError(f"{name}: no reading to export")
        return SourceEntry(
            rows=rows,
            sensors=len(sensors),
            start=start,
            end=end,
            bytes=size,
            loader=loader_settings(self.settings, name),
        )
