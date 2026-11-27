"""Real datasets: cached source readings, dataset building and the datasets table
(#9, #95)."""

import dataclasses
import json
import logging
import logging.handlers
import os
from collections.abc import Callable
from threading import Lock
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from guardian_layer.ai.dataset_factory import DatasetFactory
from guardian_layer.ai.datasets.parquet.manifest import loader_settings
from guardian_layer.ai.datasets.parquet.reader import ParquetReadings
from guardian_layer.ai.datasets.windows import LabelledWindows, process_window
from guardian_layer.utils.config import get_settings
from guardian_layer.utils.dataset_config import DatasetSettings, get_dataset_settings
from guardian_layer.utils.schema import SourceReadings, WindowDataset
from research.shared.parallel import sized_pool
from research.shared.paths import cache_root
from research.shared.report import frame_rows, markdown_table, rows_frame
from research.shared.settings import get_research_settings


class ReadingsCache:
    """State of the readings cache: the sensors each source's read dropped as too
    fast (the notebook's FAST_SENSORS global)."""

    def __init__(self) -> None:
        self.fast_sensors: dict[str, list[str]] = {}  # source -> sensors dropped


_lock = Lock()
_cache: ReadingsCache | None = None


def get_readings_cache() -> ReadingsCache:
    """The one cache, made on first use; the lock makes check and create one step."""
    global _cache
    with _lock:
        if _cache is None:
            _cache = ReadingsCache()
        return _cache


def reset_readings_cache() -> None:
    """Forget the cached state (tests)."""
    global _cache
    with _lock:
        _cache = None


def read_key(name: str, settings: DatasetSettings) -> dict[str, Any]:
    """The settings ``read`` depends on, as the cache file stores them."""
    injection = settings.injection
    every_hours = injection.sample_every_hours.get(name, 1)
    wanted: dict[str, Any] = {
        "sample_seconds": injection.sample_seconds.get(name),
        # not in SourceReadings: stored next to it in the cache file
        "max_readings": injection.max_readings,
        "fast_sensor_share": injection.fast_sensor_share,
        # the loader's own settings: a changed one must reach the Parquet read,
        # which refuses a copy exported with other settings (#158)
        "loader": json.dumps(loader_settings(settings, name), sort_keys=True),
    }
    if every_hours > 1:  # the blocks shape only a sampled read
        wanted |= {"every_hours": every_hours, "block_hours": injection.block_hours}
    return wanted


def read_source(name: str, settings: DatasetSettings) -> SourceReadings:
    """The source's readings from the Parquet copy at datasets.root (#158)."""
    windows = LabelledWindows(settings)
    period, every_hours = windows.check_source(name)
    raw = ParquetReadings(settings).raw(name)
    return windows.finish(name, raw, period, every_hours)


def source_readings(
    name: str, settings: DatasetSettings | None = None, suffix: str = ""
) -> SourceReadings:
    """The source's readings, from the cache when read with these settings.

    ``suffix`` names a second cache file, for a source read another way (section 9's
    Array of Things in 24 h blocks): one file never holds two reads in turn.
    ``settings`` defaults to the project's dataset settings.
    """
    settings = settings or get_dataset_settings()
    fast_sensors = get_readings_cache().fast_sensors
    path = cache_root() / "readings" / f"{name}{suffix}.npz"
    wanted = read_key(name, settings)
    if path.exists():
        with np.load(path) as cached:
            if all(
                key in cached and cached[key].item() == value
                for key, value in wanted.items()
            ):
                fast_sensors[name] = cached["fast_sensors"].tolist()
                return SourceReadings.from_arrays(cached)

    # read only logs the sensors it drops as too fast: catch them for the table
    caught = logging.handlers.BufferingHandler(capacity=1_000_000)
    windows_log = logging.getLogger("guardian_layer.ai.datasets.windows")
    windows_log.addHandler(caught)
    try:
        data = read_source(name, settings)
    finally:
        windows_log.removeHandler(caught)
    # only the fast-sensor warning lists names: "Read source" logs a sensor count
    fast_sensors[name] = [
        sensor
        for record in caught.buffer
        if isinstance(sensors := getattr(record, "sensors", None), list)
        for sensor in sensors
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = path.with_name(
        path.name + ".part"
    )  # an interrupted save is not cached
    with partial_path.open("wb") as file:
        np.savez(
            file,
            fast_sensors=np.array(fast_sensors[name], dtype=np.str_),
            max_readings=np.array(settings.injection.max_readings),
            fast_sensor_share=np.array(settings.injection.fast_sensor_share),
            loader=np.array(wanted["loader"]),
            **data.to_arrays(),
        )
    os.replace(partial_path, path)
    return data


def build_dataset(
    method: str,
    injection_seed: int,
    kinds: tuple[str, ...] | None = None,
    process: Callable[..., dict[str, dict[str, float]]] = process_window,
    columns: tuple[str, ...] | None = None,
    datasets: tuple[str, ...] | None = None,
) -> WindowDataset:
    """Features of every sensor-window of these sources, after injecting faults with
    this seed: LabelledWindows.build per source, joined.

    ``process`` and ``columns`` swap in another feature builder (section 7).
    ``kinds`` defaults to the fault kinds and ``datasets`` to ``common.datasets``
    (Intel Lab alone keeps the results comparable with the committed results.md).
    """
    if kinds is None:
        kinds = get_dataset_settings().injection.fault_kinds
    if datasets is None:
        datasets = get_research_settings().common.datasets
    builder = LabelledWindows(method=method)
    parts = [
        builder.build(source_readings(name), injection_seed, kinds, process, columns)
        for name in datasets
    ]
    return join_parts(parts, list(datasets))


def join_parts(parts: list[WindowDataset], names: list[str]) -> WindowDataset:
    """Several sources' (or runs') WindowDatasets as one, ``names`` one per part."""
    arrays = [
        f.name
        for f in dataclasses.fields(WindowDataset)
        if f.name not in ("spreads", "window")
    ]
    # window numbers restart at 0 per source: shift each source past the one before,
    # so code keyed on window numbers never mixes sources
    offsets = np.cumsum([0, *(part.window.max(initial=-1) + 1 for part in parts[:-1])])
    return WindowDataset(
        **{f: np.concatenate([getattr(part, f) for part in parts]) for f in arrays},
        window=np.concatenate(
            [part.window + offset for part, offset in zip(parts, offsets, strict=True)]
        ),
        # one spread per source and type, e.g. "intel_lab:temperature"
        spreads={
            f"{name}:{kind}": spread
            for name, part in zip(names, parts, strict=True)
            for kind, spread in part.spreads.items()
        },
    )


def train_kinds() -> tuple[str, ...]:
    """Fault kinds plus the fabricated ones (#55): what the datasets table injects."""
    injection = get_dataset_settings().injection
    return (*injection.fault_kinds, *injection.fabricated_kinds)


def datasets_main(method: str | None = None, seed: int = 0) -> None:
    """Print the datasets table; ``method`` defaults to the preprocess default."""
    method = method or get_settings().preprocess.default_method
    names, by_label = datasets_load()
    frame = datasets_build(names, method, seed, by_label)
    print(markdown_table(frame_rows(frame)))


def datasets_load() -> tuple[list[str], dict[str, list[str]]]:
    """The sources in table order (first_sources first) and each label's kinds."""
    common = get_research_settings().common
    names = [
        *common.first_sources,
        *(name for name in DatasetFactory.names() if name not in common.first_sources),
    ]
    labels = get_dataset_settings().injection.labels
    by_label: dict[str, list[str]] = {}  # label -> its kinds; spoof has no label
    for kind in train_kinds():
        label = str(labels[kind]) if kind in labels else "no label"
        by_label.setdefault(label, []).append(kind)
    return names, by_label


def datasets_build(
    names: list[str], method: str, seed: int, by_label: dict[str, list[str]]
) -> pd.DataFrame:
    """One row a source (its dataset built), printed as it finishes; every row
    filled to the longest row's columns. The sources build one after another, each
    split across the chunk pool."""
    common = get_research_settings().common
    rows: dict[str, dict[str, str]] = {}
    for name in names:
        title = f"{name} (reported only)" if name in common.reported_only else name
        rows[title] = dataset_status(name, method, seed, by_label)
        # progress: the first read of a big source takes hours
        print(f"{title}: " + ", ".join(f"{k} {v}" for k, v in rows[title].items()))
    # markdown_table takes its columns from the first row; fill the short rows
    columns = max(rows.values(), key=len)
    return rows_frame(
        {name: dict.fromkeys(columns, "") | row for name, row in rows.items()}
    )


def dataset_status(
    name: str, method: str, seed: int, by_label: dict[str, list[str]]
) -> dict[str, str]:
    """dataset_row, or a status row when the source is missing or fails."""
    try:
        return dataset_row(name, method, seed, by_label)
    except FileNotFoundError:
        return {"status": "missing"}
    except ValueError as error:  # e.g. no reading left, no eligible sensor-window
        # "|" would split the table cell
        return {"status": f"error: {error}".replace("|", "/")}


def dataset_row(
    name: str, method: str, seed: int, by_label: dict[str, list[str]]
) -> dict[str, str]:
    """One source's row of the datasets table."""
    if name not in get_dataset_settings().injection.sample_seconds:
        return {"status": "not configured"}
    started = perf_counter()
    data = source_readings(name)
    read_seconds = perf_counter() - started
    started = perf_counter()
    builder = LabelledWindows(method=method)
    pool = sized_pool(builder, data)
    built = builder.build(
        data,
        seed,
        train_kinds(),
        chunks=pool.chunks,
        run=pool.run,
        trusted=True,
    )
    build_seconds = perf_counter() - started
    every = int(data.info.every_hours)
    return {
        "status": "ok",
        "sample period": f"{float(data.info.sample_seconds):g} s",
        "sampled hours": (
            f"{int(data.info.block_hours)}/{every}" if every > 1 else "all"
        ),
        "readings kept": f"{len(data.readings.slot):,}",
        "dropped fast sensors": str(len(get_readings_cache().fast_sensors[name])),
        "windows": f"{len(np.unique(built.window)):,}",
        "sensor-windows": f"{len(built.kind):,}",
        **{
            f"injected {label}": f"{int(np.isin(built.kind, kinds).sum()):,}"
            for label, kinds in by_label.items()
        },
        "real faults": f"{int(built.real_fault.sum()):,}",
        "events": f"{int(built.event.sum()):,}",
        "read": f"{read_seconds:.0f} s",
        "build": f"{build_seconds:.0f} s",
    }
