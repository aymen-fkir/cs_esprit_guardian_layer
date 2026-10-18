"""Helpers every dataset loader shares: paths, file opening, times and numbers."""

import gzip
import math
from collections.abc import Collection
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

from guardian_layer.utils.config import DatasetSettings
from guardian_layer.utils.helpers import find_project_root


def dataset_path(settings: DatasetSettings, *parts: str) -> Path:
    """A file under ``datasets.root``; raises if it is not there."""
    # an absolute root replaces the project root (pathlib's join rule)
    path = (find_project_root() or Path.cwd()) / settings.root / Path(*parts)
    if not path.exists():
        raise FileNotFoundError(
            f"dataset file not found: {path} "
            f"(set datasets.root in config/settings.yaml, now {settings.root!r})"
        )
    return path


def open_text(path: Path) -> TextIO:
    """A text stream of a plain or ``.gz`` file (UTF-8, bad bytes replaced)."""
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="")
    return path.open(encoding="utf-8", errors="replace", newline="")  # "" for csv


def to_utc(text: str, fmt: str | None = None) -> datetime:
    """An aware UTC time; ISO when ``fmt`` is None, naive times read as UTC."""
    moment = (
        datetime.fromisoformat(text) if fmt is None else datetime.strptime(text, fmt)
    )
    if moment.tzinfo is None:  # the sources give local lab/city time: only gaps matter
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def parse_float(text: str, missing: Collection[str] = ()) -> float | None:
    """The number, or None for empty, non-numeric, NaN/inf or a listed sentinel."""
    text = text.strip()
    if text in missing:
        return None
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None
