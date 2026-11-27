"""Cut the shared Parquet copy from the full one (#158).

A sampled source keeps only the hours of its short- and long-model sampling pairs,
which are recorded in the manifest so a read with other settings fails loudly. Every
other source is copied whole. Re-cut from the full copy when sampling changes.
"""

import shutil
from pathlib import Path

import polars as pl

from guardian_layer.ai.datasets.parquet.exceptions import ParquetSettingsMismatch
from guardian_layer.ai.datasets.parquet.manifest import (
    cut_pairs,
    read_manifest,
    write_manifest,
)
from guardian_layer.ai.datasets.parquet.reader import block_filter, scan_parts
from guardian_layer.models import ParquetManifest, SourceEntry
from guardian_layer.utils.dataset_config import DatasetSettings
from guardian_layer.utils.logger import get_logger

logger = get_logger(__name__)


def cut_copy(full: Path, out: Path, settings: DatasetSettings) -> ParquetManifest:
    """Writes the shared copy of the full copy in ``full`` to ``out``."""
    manifest = ParquetManifest()
    for name, entry in sorted(read_manifest(full).sources.items()):
        partial = out / f"{name}.part"
        shutil.rmtree(partial, ignore_errors=True)
        try:
            manifest.sources[name] = cut_source(
                full / name, partial, entry, cut_pairs(settings, name)
            )
        except BaseException:  # no half source is left for a read to find
            shutil.rmtree(partial, ignore_errors=True)
            raise
        shutil.rmtree(out / name, ignore_errors=True)
        partial.rename(out / name)
        write_manifest(out, manifest)
        logger.info("Cut source", source=name, rows=manifest.sources[name].rows)
    return manifest


def cut_source(
    source: Path, partial: Path, entry: SourceEntry, pairs: list[tuple[int, int]]
) -> SourceEntry:
    """The source's parts in ``partial``, filtered to the pairs (whole without any),
    and its entry."""
    if not pairs:
        shutil.copytree(source, partial)
        return entry
    # a copy that is already cut holds only its own pairs' hours
    if entry.cuts and not set(pairs) <= set(entry.cuts):
        raise ParquetSettingsMismatch(
            f"{source.name}: the input copy holds only the sampling pairs "
            f"{', '.join(map(str, entry.cuts))}, not {', '.join(map(str, pairs))}; "
            "cut from the full copy"
        )
    partial.mkdir(parents=True)
    path = partial / "part-00000.parquet"
    scan = scan_parts(source).filter(block_filter(pairs))
    scan.sink_parquet(path, compression="zstd", statistics=True)
    stats = (
        pl.scan_parquet(path, glob=False)
        .select(
            rows=pl.len(),
            sensors=pl.col("sensor_id").n_unique(),
            start=pl.col("timestamp").min(),
            end=pl.col("timestamp").max(),
        )
        .collect()
        .row(0, named=True)
    )
    if not stats["rows"]:
        raise ValueError(f"{source.name}: no reading in the sampling pairs {pairs}")
    return SourceEntry(
        rows=stats["rows"],
        sensors=stats["sensors"],
        start=stats["start"],
        end=stats["end"],
        bytes=path.stat().st_size,
        loader=entry.loader,
        cuts=pairs,
    )
