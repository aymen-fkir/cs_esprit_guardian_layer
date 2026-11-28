"""manifest.json and README.md of a Parquet copy, and the checks a read runs (#158).

A copy is readable with the current settings when the loader settings each source
was exported with are unchanged and, for a cut source, the current
(every_hours, block_hours) pair is one the copy was cut to. Anything else would
build a different dataset without a word.
"""

import os
from pathlib import Path

from pydantic import BaseModel, JsonValue

from guardian_layer.ai.datasets.parquet.exceptions import ParquetManifestMissing
from guardian_layer.models import PARQUET_SCHEMA, ParquetManifest, SourceEntry
from guardian_layer.utils.dataset_config import DatasetSettings


def read_manifest(folder: Path) -> ParquetManifest:
    """The copy's manifest; raises when the folder is not a Parquet copy."""
    path = folder / "manifest.json"
    if not path.is_file():
        raise ParquetManifestMissing(f"no Parquet manifest at {path}")
    return ParquetManifest.model_validate_json(path.read_text(encoding="utf-8"))


def write_manifest(folder: Path, manifest: ParquetManifest) -> None:
    """Writes manifest.json (whole or not at all) and the README beside it."""
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / "manifest.json.part"
    partial.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    os.replace(partial, folder / "manifest.json")
    (folder / "README.md").write_text(readme(manifest), encoding="utf-8")


def readme(manifest: ParquetManifest) -> str:
    """What the folder is, its columns and its sources."""
    lines = [
        "# Guardian Layer datasets as Parquet",
        "",
        "One folder per source, holding Parquet parts (zstd) with one row per reading",
        "in loader order. Read a source with `pl.scan_parquet('<source>/*.parquet')`,",
        "or point `datasets.root` in `config/datasets.yaml` at this folder.",
        "",
        "A source with cut pairs holds only the hours of those",
        "(every_hours, block_hours) sampling pairs: our code refuses to read it with",
        "other sampling settings. `manifest.json` records the pairs and the loader",
        "settings each source was exported with.",
        "",
        "## Columns",
        "",
        "| column | type |",
        "|---|---|",
        *(f"| `{name}` | {dtype.__name__} |" for name, dtype in PARQUET_SCHEMA.items()),
        "",
        "Null in `lower_range`, `upper_range`, `lat`, `lon` and `label` means none.",
        "`packet_order` counts from 1 per sensor over the exported rows, except in",
        "`intel_lab`, where it is the mote's epoch (a reboot restarts it).",
        "",
        "## Sources",
        "",
        "| source | rows | sensors | MB | cut pairs |",
        "|---|---|---|---|---|",
        *(
            f"| {name} | {entry.rows:,} | {entry.sensors:,} | "
            f"{entry.bytes / 1e6:,.1f} | {', '.join(map(str, entry.cuts)) or 'all'} |"
            for name, entry in sorted(manifest.sources.items())
        ),
        "",
    ]
    return "\n".join(lines)


def loader_settings(settings: DatasetSettings, source: str) -> dict[str, JsonValue]:
    """The source's own loader settings as JSON; {} for a source without any."""
    section = getattr(settings, source, None)
    if not isinstance(section, BaseModel):
        return {}
    return section.model_dump(mode="json")


def cut_pairs(settings: DatasetSettings, source: str) -> list[tuple[int, int]]:
    """The (every_hours, block_hours) pairs a shared copy keeps of the source.

    The short model's pair for every sampled source, plus the long model's for a
    source ``long_injection`` names itself (only those are read in long blocks).
    """
    injection, long = settings.injection, settings.long_injection
    if source not in injection.sample_every_hours:
        return []
    pairs = [(injection.sample_every_hours[source], injection.block_hours)]
    if source in long.sample_every_hours:
        pairs.append((long.sample_every_hours[source], long.block_hours))
    return pairs


def current_pair(settings: DatasetSettings, source: str) -> tuple[int, int]:
    """The (every_hours, block_hours) pair these settings read the source with."""
    injection = settings.injection
    return injection.sample_every_hours.get(source, 1), injection.block_hours


def mismatch(entry: SourceEntry, source: str, settings: DatasetSettings) -> str | None:
    """Why the copy's source cannot be read with these settings, or None."""
    exported, now = entry.loader, loader_settings(settings, source)
    changed = sorted(
        key for key in exported.keys() | now.keys() if exported.get(key) != now.get(key)
    )
    if changed:
        return (
            f"{source}: loader settings changed since the export: {changed} "
            f"(exported {[exported.get(k) for k in changed]}, "
            f"now {[now.get(k) for k in changed]}); export the source again"
        )
    pair = current_pair(settings, source)
    if entry.cuts and pair not in entry.cuts:
        return (
            f"{source}: the copy holds only the sampling pairs "
            f"{', '.join(map(str, entry.cuts))} (every_hours, block_hours), but the "
            f"settings ask for {pair}; read the full copy or cut a new one"
        )
    return None
